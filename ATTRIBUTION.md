# Attribution

## Datasets and pretrained model

- **DEAM:** Mohammad Soleymani, Anna Aljanaki, and Yi-Hsuan Yang. MediaEval Database for Emotional Analysis of Music. [Official dataset](https://cvml.unige.ch/databases/DEAM/) and [manual](https://cvml.unige.ch/databases/DEAM/manual.pdf). Used for valence and arousal supervision and track metadata.
- **FMA:** Michaël Defferrard, Kirell Benzi, Pierre Vandergheynst, and Xavier Bresson. *FMA: A Dataset for Music Analysis*, ISMIR 2017. [Official repository](https://github.com/mdeff/fma). Used for audio, genre labels and official splits.
- **Video2Reaction:** *Video2Reaction: Mapping Video to Audience Reaction Distribution in the Wild*. [Dataset](https://huggingface.co/datasets/infofusionlab/Video2Reaction), [paper](https://arxiv.org/abs/2607.06875). Used for visual features and audience-reaction labels.
- **Vision Transformer:** Alexey Dosovitskiy et al., *An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale*. [Pretrained ViT model](https://huggingface.co/google/vit-base-patch16-224).

## Software

The implementation uses [PyTorch](https://pytorch.org/), [scikit-learn](https://scikit-learn.org/), [Librosa](https://librosa.org/), [Transformers](https://huggingface.co/docs/transformers), [OpenCV](https://opencv.org/), [PySceneDetect](https://www.scenedetect.com/), [FFmpeg](https://ffmpeg.org/), and [Gradio](https://www.gradio.app/), plus the other packages in `requirements.txt`. Their respective licenses apply.

## AI assistance

ChatGPT was used to generate the Gradio interface and assist with FMA integration, project structure refactoring, and documentation polishing.

## Media and licenses

DEAM and FMA tracks have their own licensing conditions. FMA contains tracks under different licenses; do not assume every track may be redistributed or used commercially. The Video2Reaction source clips and the example video may be subject to third-party rights. The example video's source is not documented in the project. Raw datasets, large encoder files and example/output videos are excluded from Git by default. Verify the applicable permissions before publishing audio, videos, or model artifacts.
