### 🎉 The Source Image is the Best Attention for Infrared and Visible Image Fusion

#### ✨ We sincerely thank the reviewers, AC and AC triplet of this paper, for their responsibility, dedication, professionalism, and recognition. Meanwhile, we would like to express our gratitude to all the reviewers and ACs. Together, you have created a favorable academic environment, which will enable us to go further. 

#

🌟 Official implementation of the ICCV 2025 paper:  
**The Source Image is the Best Attention for Infrared and Visible Image Fusion**  
*Song Wang*, *Xie Han*, *Liqun Kuang<sup>*</sup>*, *Boying Wang*, *Zhongyu Chen*, *Zherui Qiao*, *Fan Yang*, *Xiaoxia Liu*, *Bingyu Zhang*, *Zhixun Wang* 
\
*School of Computer Science and Technology, North University of China, Taiyuan, 030051, China*\
*Shanxi Key Laboratory of Machine Vision & Virtual Reality, Taiyuan, 030051, China*\
*Shanxi Vision Information Processing and Intelligent Robot Engineering Research Center, Taiyuan, 030051, China*\
[[Paper]](https://openaccess.thecvf.com/content/ICCV2025/papers/Wang_The_Source_Image_is_the_Best_Attention_for_Infrared_and_ICCV_2025_paper.pdf) |
[[Poster]](https://iccv.thecvf.com/media/PosterPDFs/ICCV%202025/1268.png?t=1759630753.7333565) |
[[Video]](https://www.youtube.com/watch?v=EbD_1efCYfU)

---

<!-- ## 🚀 Highlights
- ⚡ **Code and weights are released.**  -->


### 🛠️ Environments
```bash
cuda=11.2
python=3.8.18
imageio==2.32.0
numpy==1.24.4
opencv-python==4.8.1.78
pillow==10.0.1
timm==0.9.10
torch==1.10.0+cu111
torchaudio==0.10.0+cu111
torchvision==0.11.0+cu111
einops==0.7.0
tqdm==4.66.1
kornia==0.7.0
```

### 📉 Training datasets
[MSRS_train](https://github.com/Linfeng-Tang/MSRS/tree/main/train) | [RoadScene](https://github.com/hanna-xu/RoadScene)


### 📈 Testing datasets
[MSRS_test](https://github.com/Linfeng-Tang/MSRS/tree/main/test) | [M<sup>3</sup>FD_Fusion](https://github.com/JinyuanLiu-CV/TarDAL) | [TNO_baidu](https://pan.baidu.com/s/1zHQV7FVRgRabmIGs4E4XiA?pwd=6dpr) | [TNO_google](https://drive.google.com/drive/folders/1yURIsV9R9kEYLQovQ-vPogUkXqrIZswA?usp=drive_link)



### 📐 The code of metric evaluation
[Evaluation-for-Image-Fusion](https://github.com/Linfeng-Tang/Evaluation-for-Image-Fusion)



### ⚠️⚠️⚠️ Correction to the FPS Results in Table 5
At the time of conducting the experiments, I was unaware of the need for CUDA synchronization when measuring inference time. I sincerely apologize for this oversight.

I have fixed the timing bug in `test.py`. The corrected FPS results obtained with CUDA synchronization are presented below. The average resolution is indicated in parentheses, in the format of height &times; width. (GPU: NVIDIA TITAN RTX; CPU: Intel Core i9-9900K)

<table style="border-collapse: collapse; border-top: 1px solid #d0d7de; border-bottom: 1px solid #d0d7de;">
  <thead>
    <tr>
      <th colspan="4" style="text-align: center;">FPS with CUDA Synchronization</th>
    </tr>
    <tr>
      <th>Model</th>
      <th>MSRS (480 &times; 640)</th>
      <th>M<sup>3</sup>FD (370 &times; 497)</th>
      <th>TNO (458 &times; 618)</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>SwinFusion</td>
      <td align="center">0.589</td>
      <td align="center">0.973</td>
      <td align="center">0.648</td>
    </tr>
    <tr>
      <td>CDDFuse</td>
      <td align="center">3.065</td>
      <td align="center">5.256</td>
      <td align="center">3.301</td>
    </tr>
    <tr>
      <td>Ours (SIBA)</td>
      <td align="center">11.222</td>
      <td align="center">18.434</td>
      <td align="center">11.437</td>
    </tr>
  </tbody>
</table>



### 🚩 Citation
```bibtex
@InProceedings{Wang_2025_ICCV,
    author    = {Wang, Song and Han, Xie and Kuang, Liqun and Wang, Boying and Chen, Zhongyu and Qiao, Zherui and Yang, Fan and Liu, Xiaoxia and Zhang, Bingyu and Wang, Zhixun},
    title     = {The Source Image is the Best Attention for Infrared and Visible Image Fusion},
    booktitle = {Proceedings of the IEEE/CVF International Conference on Computer Vision (ICCV)},
    month     = {October},
    year      = {2025},
    pages     = {13513-13522}
}
```

<!-- #
[![License](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
![License](https://img.shields.io/badge/License-GPLv3-blue.svg)
![DOI](https://img.shields.io/badge/DOI-10.xxx/xxxxx-blue) -->

