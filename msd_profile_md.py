
import traceback
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import os
from scipy import stats 

import argparse

import multiprocessing
from multiprocessing import Queue
from functools import partial

from ase.io import read, write

import logging


# @jit(nopython=True)
def _cal_Rsquare(init_traj, end_traj):
    '''
    msg: calculate Rsquare
    param {*} init_traj
    param {*} end_traj
    rewirte {*} np.mean(np.power(end_traj - init_traj, 2), axis=0)
    '''
    # a = np.power(end_traj - init_traj, 2)
    # res = np.zeros(3)
    # for i in prange(3):
    #     res[i] = a[:, i].mean()

    # return res

    return np.square(end_traj - init_traj).mean(axis=0)


# @jit(nopython=True)
# def intersect1d(lst1, lst2):
#     '''
#     # rewirte np.intersect1d(GB_index0, GB_index1)
#     '''
#     return np.array(list(set(lst1).intersection(set(lst2))))


class msd_profiler():
    def __init__(self, path, filename, dt, num_of_core, select_type='self'):

        self.save_path = os.path.join(path, 'MSD_{}'.format(filename.split('.')[0]))
        if not os.path.exists(self.save_path):
            os.makedirs(self.save_path)
        
        self.dt = dt
        
        self.path = path
        self.num_of_core = num_of_core
        self.select_type = select_type
        self.filename = filename
        # self.write_path = os.path.dirname(self.path)

        self.traj_path = os.path.join(self.path, filename)                    
        self.traj = read(self.traj_path, index=":")                           
        self.traj_len = len(self.traj)  

        if select_type != 'self': # if select_type is 'self' -> calculate self-diffusivity
            print('NOT self-diffusivity, consider only element {}'.format(select_type))
            for atoms in self.traj:
                del atoms[[atom.symbol != select_type for atom in atoms]]

        print('[INFO]   ASE read complete! total traj {}'.format(self.traj_len))


    def _detect_PBC(self, init_pos=0):                                        
        '''
        msg: See if cross the boundary, if yes, update Atoms.positions
        param {*} self
        param {*} init_pos
        return {*}
        1. calculate delta R based on images arr in last loop
        2. update init_traj (end_traj in last loop) 
        3. update images arr base on delta R, used for next loop
        '''

        logger = logging.getLogger('mylogger')
        logger.setLevel(logging.INFO)
        fh = logging.FileHandler(os.path.join(self.save_path, 'image_pbc.log')) 
        fh.setLevel(logging.INFO)
        logger.addHandler(fh)                                                 

        images_list = list()
        images = np.zeros((len(self.traj[init_pos]), 3))  # [#atoms, 3]   

        for i in range(init_pos, len(self.traj) - 1):                           
            init_traj = self.traj[i]
            end_traj = self.traj[i + 1]

            # record the delta before changing position (this is to update init_traj in next loop!)
            delta_R = end_traj.get_positions() - init_traj.get_positions() 

            cell_x = init_traj.cell[0, 0]
            cell_y = init_traj.cell[1, 1]
            cell_z = init_traj.cell[2, 2]
            
            '# x direction'
            delta_1d = delta_R[:, 0]
            # cross the positive boundary, record PBC_bool and image               
            images[:, 0][delta_1d < -cell_x / 2 ] += 1
            # cross the negative boundary
            images[:, 0][delta_1d > cell_x / 2] -= 1

            '# y direction'
            delta_1d = delta_R[:, 1]
            # cross the positive boundary
            images[:, 1][delta_1d < -cell_y / 2] += 1
            # cross the negative boundary
            images[:, 1][delta_1d > cell_y / 2] -= 1

            '# z direction'
            delta_1d = delta_R[:, 2]
            # cross the positive boundary
            images[:, 2][delta_1d < -cell_z / 2] += 1
            # cross the negative boundary
            images[:, 2][delta_1d > cell_z / 2] -= 1

            # this is for end_traj (t=1...N) because for t=0 init_traj not need to change 
            images_list.append(images.copy())                                  

            logger.info('{}  X: image{}    Y: image{}     Z: image{} '.format(i, np.mean(images[:, 0]), np.mean(images[:, 1]), np.mean(images[:, 2]),))

        for i, t_ind in enumerate(range(init_pos + 1, len(self.traj))):
            t = self.traj[t_ind]
            images = images_list[i]
            t.positions[:, 0] += cell_x * images[:, 0]
            t.positions[:, 1] += cell_y * images[:, 1]
            t.positions[:, 2] += cell_z * images[:, 2]


        if len(self.traj) > 1000:
            interv = int(len(self.traj) / 100)
        else:
            interv = 1
        write(os.path.join(self.save_path, 'no_pbc_{}'.format(self.filename)), self.traj[::interv])

        print('[INFO]   converting traj into no_pbc version done')



    def cal_md_msd(self, pos):
        """
        calculate MSD based on Zheng-long Chen's MD book 
        :param part_type_NO: your type id of the particle
        :param init_pos: the starting point to calculate r0
        :return: None
        """
        sub_msd = np.arange(1, self.traj_len - pos, self.interval)
        deltaR_arr = np.full((len(sub_msd), 3), np.nan, dtype=np.float32)
        time_arr =  np.full(len(sub_msd), np.nan, dtype=np.float32)  # x axis

        # get the index of init_pos
        init_positions = self.traj[pos].get_positions()         
        # init_cell = self.traj[pos].cell[:]
        # GB_index0 = self._get_GB_index(init_positions, init_cell)

        for i, n in enumerate(sub_msd):
            # get the index of end_pos
            end_pos = pos + n
            
            end_positions = self.traj[end_pos].get_positions()
            # end_cell = self.traj[end_pos].cell[:]
            # GB_index1 = self._get_GB_index(end_positions, end_cell)

            # consider the atoms within the GB region
            # GB_index_sect = intersect1d(GB_index0, GB_index1)
            # GB_index_sect = np.intersect1d(GB_index0, GB_index1, assume_unique=True, return_indices=False)

            # get the position with intersected atoms
            # init_traj = init_positions
            # end_traj = end_positions
            # init_traj = self.traj[pos].get_positions()
            # end_traj = self.traj[end_pos].get_positions()

            # core function!
            # constantly change the image_arr_iter
            delta_R = _cal_Rsquare(init_positions, end_positions)              

            time = self.dt * n

            deltaR_arr[i] = delta_R
            time_arr[i]  = time
        
        print('[info] init_pos={} done'.format(pos))

        # return int(pos/self.interval), deltaR_arr, time_arr
        return deltaR_arr, time_arr


    def cal_average_msd(self, init_pos, end_pos, interval):                   
        '''
        take time average of the msd list
        '''
        self.init_pos = int(self.traj_len * init_pos)
        self.end_pos = int(self.traj_len * end_pos)
        self.interval = interval

        self.traj = self.traj[self.init_pos: self.end_pos+1]              
        self.traj_len = len(self.traj)                                    
        
        # Update the Atoms.position based on if PBC event happen
        self._detect_PBC() # init_pos is always 0 because self.traj is already trimmed

        enumer_lst = list(np.arange(0, self.traj_len - 1, self.interval))       
        # self.tot_interval = len(enumer_lst)   

        # if msd_len == 1 then not time averaged
        # msd_len = 2 # NOTE: for benchmarking
        # msd_len = floor(arr_shape / 2) # NOTE: FOR MD ONLY: MSD definition from ChenZhengLong's
        # msd_len = self.tot_interval 

        # init the array full of np.nan
        # ave_msd_arr = np.full((self.tot_interval, self.tot_interval), np.nan)  
        # ave_msd_x_arr = np.full((msd_len, msd_len), np.nan, dtype=np.float32)  # y axis  
        # ave_msd_y_arr = np.full((msd_len, msd_len), np.nan, dtype=np.float32)  # y axis  
        # ave_msd_z_arr = np.full((msd_len, msd_len), np.nan, dtype=np.float32)  # y axis  
        # ave_time_arr  = np.full((msd_len, msd_len), np.nan, dtype=np.float32)  # x axis
        

        '''
        # call multiprocessing for speed up
        # result: [init_pos, (msd_arr, msd_arr_x, msd_arr_y, msd_arr_z, time_arr)]
        '''
        
        with multiprocessing.Pool(self.num_of_core) as p:
            result = p.map(
                partial(self.cal_md_msd, ),
                enumer_lst,
            ) 
            # for res in result:
            #     i = res[0]
            #     ave_msd_x_arr[i] = res[1][:, 0]
            #     ave_msd_y_arr[i] = res[1][:, 1]
            #     ave_msd_z_arr[i] = res[1][:, 2]
            #     ave_time_arr[i] = res[2]
            
        ave_msd_arr = list()
        ave_time_arr = list()
        for i in range(len(result)):
            ave_msd_arr.append(result[i][0])
            ave_time_arr.append(result[i][1])
        ave_msd_arr = np.concatenate(ave_msd_arr, axis=0)
        ave_time_arr = np.concatenate(ave_time_arr, axis=0)

        # take the time average!! (skip the np.nan)
        # print(ave_msd_x_arr.shape)
        # ave_msd_x_arr = np.nanmean(ave_msd_x_arr, axis=0)              
        # ave_msd_y_arr = np.nanmean(ave_msd_y_arr, axis=0)
        # ave_msd_z_arr = np.nanmean(ave_msd_z_arr, axis=0)
        # ave_time_arr  = np.nanmean(ave_time_arr,  axis=0)
        # ave_msd_arr   = np.sqrt(np.square(ave_msd_x_arr) + np.square(ave_msd_y_arr) + np.square(ave_msd_z_arr)) / 3
        ave_msd_arr_tot   = (ave_msd_arr[:, 0] + ave_msd_arr[:, 1] + ave_msd_arr[:, 2]) / 3
        print(f'[INFO]   MD MSD calculation done, ave_msd_arr shape {ave_msd_arr.shape}')

        # output the pkl and png data
        diff_tot = self.msd_pkl_png(ave_time_arr, ave_msd_arr_tot, 'tot')       
        diff_x = self.msd_pkl_png(ave_time_arr, ave_msd_arr[:, 0], 'x')
        diff_y = self.msd_pkl_png(ave_time_arr, ave_msd_arr[:, 1], 'y')
        diff_z = self.msd_pkl_png(ave_time_arr, ave_msd_arr[:, 2], 'z')

        self.save_diff_csv(diff_tot, diff_x, diff_y, diff_z, 'diff.csv')

        return

    def save_diff_csv(self, diff_tot, diff_x, diff_y, diff_z, name='diff.csv'):
        diff_dict = {'Temp':[-1], '1000/T':[-1]}
        diff_dict['steps']=[self.end_pos - self.init_pos + 1]
        diff_dict['diff_tot']=[diff_tot]
        diff_dict['diff_x']=[diff_x]
        diff_dict['diff_y']=[diff_y]
        diff_dict['diff_z']=[diff_z]

        if os.path.exists(name):
            header = False
        else:
            header = True
        pd.DataFrame(diff_dict).to_csv(self.save_path + '/{}'.format(name), mode='a+', header=header)
    
        return
    
    def msd_pkl_png(self, ave_time_arr, ave_msd_arr,  _1d):
                   
        '''
        msg: output pkl and png base on your msd list
        All of the time units are transformed into [s]
        param {*} self
        param {*} ave_msd_arr # unit: A2
        param {*} ave_time_arr # unit: fs
        param {*} init_pos
        return {*}
        '''

        '''NOTE: take the time average!!'''
        len_msd = len(np.unique(ave_time_arr))
        new_ave_time_arr = np.zeros(len_msd)
        new_ave_msd_arr = np.zeros(len_msd)
        for i, t in enumerate(np.unique(ave_time_arr)):
            new_ave_msd_arr[i] = ave_msd_arr[ave_time_arr == t].mean()
            new_ave_time_arr[i] = t

        ave_time_arr = new_ave_time_arr
        ave_msd_arr = new_ave_msd_arr
        '''NOTE: take the time average!!'''

        # NOTE: unit from fs --> 1e-15 s
        ave_time_arr = ave_time_arr * 1e-15 

        # x and y to be fitted (NOTE: first 20 %)
        fit_cutoff = int(len(ave_time_arr) * 0.05)                            
        x_fit = ave_time_arr[:fit_cutoff].flatten()                          
        y_fit = ave_msd_arr[:fit_cutoff].flatten()

        # original curve to fit the diffusion factor 
        try:
            slope, intercept, r_value, p_value, std_err = stats.linregress(x_fit, y_fit) 

            X2 = np.array([x_fit[0], x_fit[-1]])
            y2 = slope * X2 + intercept

            plt.plot(X2, y2, "g--", zorder=10)                                    

            # Unit: A2/s -- > 1e-20 m2/s 
            # directly dy/dx
            diff = slope * 1e-20 / 2

            diff_str = "%e" % diff
            decimal = float(diff_str.split("e")[0])                          
            exponent = int(diff_str.split("e")[1])                          
            dec_exp = r"${:.3f}$".format(decimal) + r"$\times 10^{{{}}}$".format(exponent) 
            diffusion_str = r"Diffusion factor: $\rm{D} = $" + dec_exp +  r"$\  \rm{m^2/s}$"   
            equation_str = r"Linear equation: $\rm y = {:.3f} + {:.5f} \  x \  (r^2={:.3f})$".format(intercept, slope, r_value)  

        except Exception as e:
            diffusion_str = 'opps error'
            equation_str = 'opps error'
            print('An Error Occured While Fitting: ' + str(e))

        '''NOTE: # Start to output matplotlib png (total length)'''
        fig, ax = plt.subplots(figsize=(9, 5))

        # choose the first figure(linear label)
        plt.title("MSD ({})".format(_1d), color="midnightblue", fontsize=14, fontweight=400,)
        plt.ylabel(r"MSD / $\rm{\AA^2}$", fontsize=10)
        plt.xlabel("Time / s", fontsize=10)

        # adjust linespace of two subfigures 
        plt.subplots_adjust(hspace=0.6)
        fig.tight_layout(pad=0.4, w_pad=0, h_pad=1)

        # linear plotting points
        plt.plot(ave_time_arr, ave_msd_arr)

        plt.annotate(equation_str, xy=(0.02, 0.85), xycoords="axes fraction")   
        plt.annotate(diffusion_str, xy=(0.02, 0.7), xycoords="axes fraction")
        txt_name = os.path.join(self.save_path, "msd_{}_{}_{}.txt".format(self.init_pos, self.end_pos, _1d))
        png_name = os.path.join(self.save_path, "msd_{}_{}_{}.png".format(self.init_pos, self.end_pos, _1d))
        plt.savefig(png_name, dpi=600)
        np.savetxt(txt_name, np.column_stack((ave_time_arr, ave_msd_arr)))
        plt.close()


        '''NOTE: # Start to output matplotlib png (short length)'''
        # fig, ax = plt.subplots(figsize=(9, 5))

        # # choose the first figure(linear label)
        # plt.title("MSD short ({})".format(_1d), color="midnightblue", fontsize=14, fontweight=400,)
        # plt.ylabel(r"MSD / $\rm{\AA^2}$", fontsize=10)
        # plt.xlabel("Time / s", fontsize=10)

        # # adjust linespace of two subfigures 
        # plt.subplots_adjust(hspace=0.6)
        # fig.tight_layout(pad=0.4, w_pad=0, h_pad=1)

        # try:
        #     plt.plot(X2, y2, "g--")
        # except:
        #     pass

        # # linear scatter points
        # plt.plot(ave_time_arr[:fit_cutoff], ave_msd_arr[:fit_cutoff])

        # plt.annotate(equation_str, xy=(0.02, 0.85), xycoords="axes fraction")
        # plt.annotate(diffusion_str, xy=(0.02, 0.7), xycoords="axes fraction")

        # png_name = os.path.join(self.save_path, "msd_{}_{}_{}_short.png".format(self.init_pos, self.end_pos, _1d))
        # plt.savefig(png_name, dpi=600)
        # plt.close()

        print(f"--output {_1d} MSD png successfully--")
        return diff

def dump2xyz(path, DT, dump_name):
    xyz_filename = dump_name +'.xyz'
    dump_path = path +  f'/{dump_name}'
    tot_len = len(os.listdir(dump_path))
    tot_traj = []

    for i in range(tot_len-1):
        ind = i*DT
        t = read(dump_path + f'/{ind}.dump')

        tot_traj.append(t)

    write(path + '/{}'.format(xyz_filename), tot_traj)

    print("--output dump extxyz successfully--")

    return xyz_filename


if __name__ == '__main__':

    parser = argparse.ArgumentParser()
    parser.description=''
    parser.add_argument("-p", "--path", help="your default path", type=str, default=os.getcwd())
    parser.add_argument("-n", "--numcore", help="num of core",  type=int, default="40")
    parser.add_argument("-dt", "--dt", help="dt, unit: fs",  type=int, default="10")
    parser.add_argument("-a", "--start", help="starting position",  type=float, default="0.0")
    parser.add_argument("-b", "--end", help="ending position",  type=float, default="1.0")
    parser.add_argument("-i", "--interval", help="interval for calculation",  type=int, default="1")
    parser.add_argument("-f", "--filename", help="filename with *.dump for calculation",  type=str, default="md0")
    # parser.add_argument("-d", "--dump", help="if use dump2xyz to ouput dump.extxyz",  type=str, default="T")
    
    args = parser.parse_args()

    PATH = args.path

    NUM_OF_CORE = args.numcore

    DT = args.dt 

    INTERVAL = args.interval # every INTERVAL*DT for MSD 
    
    INIT_POS = args.start
    END_POS = args.end 

    FILENAME = args.filename

    # if 'T' in args.dump:
    #     IF_DUMP = True
    # elif 'F' in args.dump:
    #     IF_DUMP = False

    # testing
    # PATH = '/mnt/d/Alan/PhD/AKMC/Cu_diffus/tiltGB/md/tiltGB/tilt_ratio_x1z0_cs69/1interstitial-double/700'
    # xyz_filename = 'dump_file2.extxyz'
    # NUM_OF_CORE = 10
    # END_POS = 1.0

    # NOTE: for dumping single dump files in the dump_file to a extxyz file
#    xyz_filename = dump2xyz(PATH, DT, dump_name=FILENAME)
    xyz_filename = "H3O.xyz"    
    pro = msd_profiler(PATH, xyz_filename, dt=DT, num_of_core=NUM_OF_CORE)
    pro.cal_average_msd(init_pos=INIT_POS, end_pos=END_POS, interval=INTERVAL)
   
