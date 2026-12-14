# -*- coding: utf-8 -*-
"""
Created on Mon Nov 25 14:40:56 2024

@author: kel91
"""

import numpy as np
from ase.io import read, write
from ase import Atoms

def rot_match(a, b):
    """
    Perform rotational matching between two structures.在两个结构之间执行旋转匹配。
    Returns the transformed coordinates of the first structure.返回第一个结构的变换坐标。
    """

    # Calculate centers 计算中心
    acm = np.sum(a.positions, axis=0) / len(a)
    bcm = np.sum(b.positions, axis=0) / len(b)

    # Relative positions to the center 与中心的相对位置
    ta_r = a.positions - acm
    tb_r = b.positions - bcm

    # SVD algorithm
    H = np.dot(ta_r.T, tb_r)
    U, S, V = np.linalg.svd(H)
    R = np.dot(U, V)

    # Correct for improper rotation
    if np.linalg.det(R) < 0:
        V[2] *= -1
        R = np.dot(U, V)

    # Apply rotation to the first structure对第一个结构进行旋转
    ta_r = np.dot(ta_r, R)

    return ta_r + acm

def align_all_frames(input_file, output_file):
    """
    Align all consecutive frames from an xyz file.
    Save the result as a new xyz file with adjusted coordinates.
    """
    # Read the xyz file
    structures = read(input_file, index=":")  # Read all frames
    if len(structures) < 2:
        raise ValueError("The input xyz file must contain at least two frames.")

    # Initialize a list for the adjusted structures为调整后的结构初始化一个列表
    aligned_structures = [structures[0]]  # First frame remains unadjusted第一帧仍未调整

    # Iteratively align frames 迭代对齐帧
    prev_frame = structures[0]  # Start with the first frame 从第一帧开始
    for i in range(1, len(structures)):
        current_frame = structures[i]
        # Perform rotational matching between the previous frame and the current frame 在上一帧和当前帧之间进行旋转匹配
        transformed_positions = rot_match(current_frame, prev_frame)

        # Create a new Atoms object for the transformed frame
        transformed_frame = Atoms(
            symbols=current_frame.get_chemical_symbols(),
            positions=transformed_positions,
            cell=current_frame.cell,
            pbc=current_frame.pbc
        )

        # Add the transformed frame to the list
        aligned_structures.append(transformed_frame)

        # Update prev_frame to the transformed frame
        prev_frame = transformed_frame

    # Save all aligned frames to a new xyz file
    write(output_file, aligned_structures)
    print(f"Aligned structures saved to {output_file}")

# Example usage
input_xyz = "pimdnew.pos_0.xyz"  # Input xyz file
output_xyz = "aligned_trajectory_pimdnew.xyz"  # Output xyz file
align_all_frames(input_xyz, output_xyz)