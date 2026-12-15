<div align="center">
  <img src="./images/kokorochat_logo_.png" alt="KokoroChat Logo" width="500"/>
</div>

[![CC BY-NC-SA 4.0](https://img.shields.io/badge/License-CC%20BY--NC--SA%204.0-lightgrey.svg)](https://creativecommons.org/licenses/by-nc-sa/4.0/)
[![Hugging Face Dataset](https://img.shields.io/badge/HuggingFace🤗-Dataset-ffcc66)](https://huggingface.co/datasets/UEC-InabaLab/KokoroChat)
[![Hugging Face Models](https://img.shields.io/badge/HuggingFace🤗-Models-66ccff)](https://huggingface.co/UEC-InabaLab/Llama-3.1-KokoroChat-High)
[![ACL 2025](https://img.shields.io/badge/ACL--2025-Paper-4b6ea9)](https://aclanthology.org/2025.acl-long.608/)



# KokoroChat: A Japanese Psychological Counseling Dialogue Dataset Collected via Role-Playing by Trained Counselors

## 📢 News

- **[2026-12-15]** Added an utterance-level `is_roleplay_utterance` field to every dialogue. It is `true` for utterances that belong to the role-played counseling session and `false` for out-of-role communication between the participants (e.g., scheduling before the session, technical issues, or closing remarks after it). The labels were automatically annotated by `gemini-4-hydrogen` using [this prompt](annotation/roleplay_annotation_prompt.txt).
- **[2026-12-15]** The license of KokoroChat has been changed from CC BY-NC-ND 4.0 to **[CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/)**. You may now share adapted versions of the dataset (e.g., additional annotations, translations, or derived datasets) for non-commercial purposes, provided that you give appropriate credit and distribute them under the same license.

**KokoroChat** is the largest human-collected Japanese psychological counseling dialogue dataset to date (as of June 2025). It was created through role-playing between trained counselors and includes rich, long-form dialogues and detailed client feedback on counseling quality. The dataset supports research on empathetic response generation, dialogue evaluation, and mental health-oriented language modeling.

This work has been **accepted to the main conference of ACL 2025**.
📄 [View Paper](https://aclanthology.org/2025.acl-long.608/)

A **multilingual version of KokoroChat**, including English and Chinese translations, is also available: [MultilingualKokoroChat](https://github.com/UEC-InabaLab/MultilingualKokoroChat).

<img src="images/kokorochat_example.png" alt="Example Dialogue and Feedback" width="400"/>



## 🌟 Key Features

- 6,589 dialogues, collected between 2020 and 2024
- Avg. 91.2 utterances per dialogue
- 480 trained counselors simulating online text-based counseling sessions
- 20-dimension Likert-scale client feedback for every session
- Broad topic coverage: mental health, school, family, workplace, romantic issues, etc.
<img src="images/topic_distribution.png" alt="Topic Distribution" width="400"/>


## 📊 Dataset Statistics

| Category                    | Total     | Counselor | Client    |
|----------------------------|-----------|-----------|-----------|
| **# Dialogues**            | 6,589     | -         | -         |
| **# Speakers**             | 480       | 424       | 463       |
| **# Utterances**           | 600,939   | 306,495   | 294,444   |
| **Avg. utterances/dialogue** | 91.20     | 46.52     | 44.69     |
| **Avg. length/utterance**  | 28.39     | 35.84     | 20.63     |

## 📁 Dataset Structure

Each sample contains:
- A full counseling dialogue with role labels (counselor / client) and message timestamps
- An `is_roleplay_utterance` flag on each utterance: `true` if it is part of the role-played counseling session, `false` if it is out-of-role communication (e.g., scheduling, technical issues, or closing remarks); automatically annotated by `gemini-4-hydrogen` with the prompt in [`annotation/roleplay_annotation_prompt.txt`](annotation/roleplay_annotation_prompt.txt)
- Structured client feedback on 20 dimensions (0–5 Likert scale)
- Flags for ethical concern checks (optional)
- Predicted topic label (automatically annotated by GPT-4o-mini)

👉 See the `kokorochat_dialogues` folder for the complete dataset.

## 🤗 Access on Hugging Face

You can also access our full dataset and fine-tuned models via Hugging Face:

- 📁 **Dataset**: [KokoroChat-dataset](https://huggingface.co/datasets/UEC-InabaLab/KokoroChat)

We fine-tuned three counseling dialogue models based on [**Llama-3.1-Swallow-8B-Instruct-v0.3**](https://huggingface.co/tokyotech-llm/Llama-3.1-Swallow-8B-Instruct-v0.3), using different subsets of the KokoroChat dataset filtered by client feedback score:

- 🔵 **[Llama-3.1-KokoroChat-Low](https://huggingface.co/UEC-InabaLab/Llama-3.1-KokoroChat-Low)**: Fine-tuned on 3,870 dialogues with feedback scores **< 70**
- 🟢 **[Llama-3.1-KokoroChat-High](https://huggingface.co/UEC-InabaLab/Llama-3.1-KokoroChat-High)**: Fine-tuned on 2,601 dialogues with feedback scores **between 70 and 98**
- ⚫ **[Llama-3.1-KokoroChat-Full](https://huggingface.co/UEC-InabaLab/Llama-3.1-KokoroChat-Full)**: Fine-tuned on 6,471 dialogues with feedback scores **≤ 98**

We also fine-tuned a model to **predict client feedback scores** based on the full counseling dialogue history.
- 🤖 [Llama-3.1-KokoroChat-ScorePrediction](https://huggingface.co/UEC-InabaLab/Llama-3.1-KokoroChat-ScorePrediction)

## 📄 Citation

If you use this dataset, please cite the following papers:

```bibtex
@inproceedings{qi-etal-2025-kokorochat,
  title     = {{K}okoro{C}hat: A {J}apanese Psychological Counseling Dialogue Dataset Collected via Role-Playing by Trained Counselors},
  author    = {Qi, Zhiyang and Kaneko, Takumasa and Takamizo, Keiko and Ukiyo, Mariko and Inaba, Michimasa},
  editor    = {Che, Wanxiang and Nabende, Joyce and Shutova, Ekaterina and Pilehvar, Mohammad Taher},
  booktitle = {Proceedings of the 63rd Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers)},
  month     = jul,
  year      = {2025},
  address   = {Vienna, Austria},
  publisher = {Association for Computational Linguistics},
  url       = {https://aclanthology.org/2025.acl-long.608/},
  doi       = {10.18653/v1/2025.acl-long.608},
  pages     = {12424--12443},
  isbn      = {979-8-89176-251-0}
}

@article{qi2026constructing,
  title     = {Constructing and Analyzing a Large-Scale {J}apanese Counseling Dialogue Dataset with User Feedback},
  author    = {Qi, Zhiyang and Kaneko, Takumasa and Takamizo, Keiko and Ukiyo, Mariko and Inaba, Michimasa},
  journal   = {Journal of Natural Language Processing},
  volume    = {33},
  number    = {4},
  pages     = {1955--1990},
  year      = {2026},
  doi       = {10.5715/jnlp.33.1955},
  url       = {https://www.jstage.jst.go.jp/article/jnlp/33/4/33_1955/_article/-char/ja}
}
```

## ⚖️ License

KokoroChat is released under the [**Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International (CC BY-NC-SA 4.0)**](https://creativecommons.org/licenses/by-nc-sa/4.0/) license.

[![CC BY-NC-SA 4.0][cc-by-nc-sa-image]][cc-by-nc-sa]

[cc-by-nc-sa]: http://creativecommons.org/licenses/by-nc-sa/4.0/
[cc-by-nc-sa-image]: https://licensebuttons.net/l/by-nc-sa/4.0/88x31.png
[cc-by-nc-sa-shield]: https://img.shields.io/badge/License-CC%20BY--NC--SA%204.0-lightgrey.svg
