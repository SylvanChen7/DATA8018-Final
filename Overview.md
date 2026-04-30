# Native Latent 3D Generation

1. Short introduction to 3D Generation(Task & Application, etc)
2. Short recap of 2D prior based methods([DreamFusion](/Users/pig/Workspace/HKU/DATA8018/Blog/papers/DreamFusion Text-to-3D using 2D Diffusion2022_Poole et al..pdf), multiview(/Users/pig/Workspace/HKU/DATA8018/Blog/papers/One-2-3-45++_2024_Liu et al.pdf), etc) and explain 'native'
3. Short review of directly 3D structure generation
4. Latent 3D generation(Main part)
   1. [Michelangelo](/Users/pig/Workspace/HKU/DATA8018/Blog/papers/Michelangelo Conditional 3D Shape Generation base2023_Zhao et al..pdf)(Fully implicit latents, similar to 2D latent diffusion model)
   2. Structured Latent(Why structure is needed in 3D)
      1. VecSet like([3DVec2Set](/Users/pig/Workspace/HKU/DATA8018/Blog/papers/3DShape2VecSet A 3D Shape Representation for Neur2023_Zhang et al..pdf))
      2. Voxel-based([Trellis](/Users/pig/Workspace/HKU/DATA8018/Blog/papers/Structured 3D Latents for Scalable and Versatile 3Xiang et al..pdf))
      3. VoxSet([Lattice](/Users/pig/Workspace/HKU/DATA8018/Blog/papers/LATTICE Democratize High-Fidelity 3D Generation a2025_Lai et al..pdf))
5. Current trend: Combine 3D generation & reconstruction
   1. [CUPID](/Users/pig/Workspace/HKU/DATA8018/Blog/papers/CUPID Pose-Grounded Generative 3D Reconstruction2025_Huang et al..pdf)
   2. [SAM3D](/Users/pig/Workspace/HKU/DATA8018/Blog/papers/SAM 3D 3Dfy Anything in Images2025_Team et al..pdf)
6. Future Direction
   - Scene-level
   - Part-level, articulated object
   - Mesh topology