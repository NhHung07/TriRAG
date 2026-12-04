# Phân tích lỗi — `repro_raptor_qasper`

## Phân bố các loại lỗi theo phương pháp

| method | n_total | n_wrong | missing_evidence | constraint_or_hop_omission | wrong_distractor | generation_or_hallucination |
|---|---|---|---|---|---|---|
| bm25 | 50 | 40 | 0 (0.0%) | 6 (15.0%) | 29 (72.5%) | 5 (12.5%) |
| dense | 50 | 37 | 0 (0.0%) | 11 (29.7%) | 14 (37.8%) | 12 (32.4%) |
| hybrid | 50 | 35 | 0 (0.0%) | 11 (31.4%) | 13 (37.1%) | 11 (31.4%) |
| raptor | 50 | 38 | 0 (0.0%) | 11 (28.9%) | 12 (31.6%) | 15 (39.5%) |
| raptor_hybrid | 50 | 37 | 0 (0.0%) | 8 (21.6%) | 17 (45.9%) | 12 (32.4%) |
| raptor_traversal | 50 | 38 | 0 (0.0%) | 10 (26.3%) | 12 (31.6%) | 16 (42.1%) |

## Phương pháp: `bm25` (40/50 câu F1 < 0.5)

### 1. `f9f59c171531c452bd2767dc332dc74cadee5120` — **wrong_distractor** (Truy hồi nhầm tài liệu nhiễu (không có tài liệu vàng))
- **Câu hỏi**: How many subjects does the EEG data come from?
- **Đáp án chuẩn**: `['14', '14 participants']` | **Dự đoán**: `The EEG data comes from 14 individuals.` (F1=0.29)
- **Gold docs**: `['1904.04358#s7p0']` | **Context docs**: `['1904.04358#fig0', '1904.04358#s9p0', '1904.04358#s0p1', '1904.04358#s0p2', '1904.04358#s8p0']`

### 2. `326588b1de9ba0fd049ab37c907e6e5413e14acd` — **constraint_or_hop_omission** (Bỏ sót điều kiện / thiếu bước suy luận (0 < evidence_recall < 1))
- **Câu hỏi**: what state of the art methods did they compare with?
- **Đáp án chuẩn**: `['OpenNMT, PBMT-R, Hybrid, SBMT-SARI, Dress']` | **Dự đoán**: `unknown` (F1=0.00)
- **Gold docs**: `['1810.04428#s5p4', '1810.04428#s5p5']` | **Context docs**: `['1810.04428#abs', '1810.04428#s5p3', '1810.04428#s1p2', '1810.04428#s3p3', '1810.04428#s5p4']`

### 3. `dd76130ec5fac477123fe8880472d03fbafddef6` — **wrong_distractor** (Truy hồi nhầm tài liệu nhiễu (không có tài liệu vàng))
- **Câu hỏi**: What is the state of the art described in the paper?
- **Đáp án chuẩn**: `['ELIZA,  PARRY, A.L.I.C.E., Cleverbot']` | **Dự đoán**: `unknown` (F1=0.00)
- **Gold docs**: `['1705.01214#s2p0', '1705.01214#s2p1', '1705.01214#s2p2', '1705.01214#s2p3', '1705.01214#s2p4']` | **Context docs**: `['1705.01214#s3p20', '1705.01214#s1p7', '1705.01214#s0p5', '1705.01214#s6p7', '1705.01214#s12p3']`

### 4. `e8f969ffd637b82d04d3be28c51f0f3ca6b3883e` — **generation_or_hallucination** (Truy hồi đủ bằng chứng (evidence_all = 1) nhưng LLM trả lời sai / ảo giác)
- **Câu hỏi**: Which evaluation methods are used?
- **Đáp án chuẩn**: `['Quantitative evaluation methods using ROUGE, Recall, Precision and F1.', 'standard ROGUE metric, Recall, Precision and INLINEFORM0 scores for ROGUE-1,  INLINEFORM2 scores for ROGUE-2 and ROGUE-L']` | **Dự đoán**: `The standard ROGUE metric and human evaluation are used.` (F1=0.33)
- **Gold docs**: `['1706.01678#s8p0']` | **Context docs**: `['1706.01678#s11p1', '1706.01678#s0p7', '1706.01678#s8p0', '1706.01678#abs', '1706.01678#s14p1']`

### 5. `b65a83a24fc66728451bb063cf6ec50134c8bfb0` — **wrong_distractor** (Truy hồi nhầm tài liệu nhiễu (không có tài liệu vàng))
- **Câu hỏi**: How are sentences selected from the summary graph?
- **Đáp án chuẩn**: `[' finding the important sentences from the story, extracting the key information from those sentences using their AMR graphs', ' Two methods: first is to simply pick initial few sentences,  second is to capture the relation between the two most important entities  (select the first sentence which contains both these entities).']` | **Dự đoán**: `unknown` (F1=0.00)
- **Gold docs**: `['1706.01678#s5p0', '1706.01678#s5p6']` | **Context docs**: `['1706.01678#s15p1', '1706.01678#s0p5', '1706.01678#s14p0', '1706.01678#s8p3', '1706.01678#s16p0']`

### 6. `e6583c60b13b87fc37af75ffc975e7e316d4f4e0` — **generation_or_hallucination** (Truy hồi đủ bằng chứng (evidence_all = 1) nhưng LLM trả lời sai / ảo giác)
- **Câu hỏi**: What data was presented to the subjects to elicit event-related responses?
- **Đáp án chuẩn**: `['7 phonemic/syllabic ( /iy/, /piy/, /tiy/, /diy/, /uw/, /m/, /n/ ) as well as 4 words(pat, pot, knew and gnaw)', 'KARA ONE BIBREF17 , composed of multimodal data for stimulus-based, imagined and articulated speech state corresponding to 7 phonemic/syllabic ( /iy/, /piy/, /tiy/, /diy/, /uw/, /m/, /n/ ) as well as 4 words(pat, pot, knew and gnaw)']` | **Dự đoán**: `unknown` (F1=0.00)
- **Gold docs**: `['1904.04358#s7p0']` | **Context docs**: `['1904.04358#fig0', '1904.04358#s7p0', '1904.04358#s9p3', '1904.04358#s8p0', '1904.04358#s0p2']`

### 7. `9c33b340aefbc1f15b6eb6fb3e23ee615ce5b570` — **wrong_distractor** (Truy hồi nhầm tài liệu nhiễu (không có tài liệu vàng))
- **Câu hỏi**: How was the spatial aspect of the EEG signal computed?
- **Đáp án chuẩn**: `['we use a CNN BIBREF19 , in particular a four-layered 2D CNN stacking two convolutional and two fully connected hidden layers.', 'They use four-layered 2D CNN and two fully connected hidden layers on the channel covariance matrix to compute the spatial aspect.']` | **Dự đoán**: `unknown` (F1=0.00)
- **Gold docs**: `['1904.04358#s4p0']` | **Context docs**: `['1904.04358#s0p1', '1904.04358#s11p0', '1904.04358#s9p3', '1904.04358#s5p0', '1904.04358#s8p0']`

### 8. `7ae38f51243cb80b16a1df14872b72a1f8a2048f` — **wrong_distractor** (Truy hồi nhầm tài liệu nhiễu (không có tài liệu vàng))
- **Câu hỏi**: How do they demonstrate that this type of EEG has discriminative information about the intended articulatory movements responsible for speech?
- **Đáp án chuẩn**: `['we plot T-distributed Stochastic Neighbor Embedding (tSNE) corresponding to INLINEFORM0 and V/C classification tasks in Fig. FIGREF8 .']` | **Dự đoán**: `They demonstrate this visually, showing that the speech imagery EEG possesses significant discriminative information about the intended articulatory movements responsible for natural speech synthesis.` (F1=0.00)
- **Gold docs**: `['1904.04358#fig2', '1904.04358#s9p2']` | **Context docs**: `['1904.04358#abs', '1904.04358#s0p2', '1904.04358#s0p0', '1904.04358#s0p1', '1904.04358#s1p0']`

### 9. `61a9ea36ddc37c60d1a51dabcfff9445a2225725` — **wrong_distractor** (Truy hồi nhầm tài liệu nhiễu (không có tài liệu vàng))
- **Câu hỏi**: What news article sources are used?
- **Đáp án chuẩn**: `[' the news external references in Wikipedia']` | **Dự đoán**: `Online news sources and major news outlets.` (F1=0.17)
- **Gold docs**: `['1703.10344#s0p6']` | **Context docs**: `['1703.10344#s7p1', '1703.10344#s0p3', '1703.10344#s5p12', '1703.10344#s0p2', '1703.10344#abs']`

### 10. `57f23dfc264feb62f45d9a9e24c60bd73d7fe563` — **wrong_distractor** (Truy hồi nhầm tài liệu nhiễu (không có tài liệu vàng))
- **Câu hỏi**: what is the size of the augmented dataset?
- **Đáp án chuẩn**: `['609']` | **Dự đoán**: `unknown` (F1=0.00)
- **Gold docs**: `['1811.12254#fig0', '1811.12254#fig3', '1811.12254#s1p1', '1811.12254#s3p1', '1811.12254#s7p2']` | **Context docs**: `['1811.12254#s9p0', '1811.12254#fig2', '1811.12254#s6p1', '1811.12254#s6p4', '1811.12254#s9p1']`

### 11. `4625cfba3083346a96e573af5464bc26c34ec943` — **wrong_distractor** (Truy hồi nhầm tài liệu nhiễu (không có tài liệu vàng))
- **Câu hỏi**: by how much did their model improve?
- **Đáp án chuẩn**: `['For the WikiLarge dataset, the improvement over baseline NMT is 2.11 BLEU, 1.7 FKGL and 1.07 SARI.\nFor the WikiSmall dataset, the improvement over baseline NMT is  8.37 BLEU.', '6.37 BLEU']` | **Dự đoán**: `unknown` (F1=0.00)
- **Gold docs**: `['1810.04428#s5p6', '1810.04428#s5p7']` | **Context docs**: `['1810.04428#s5p3', '1810.04428#s1p0', '1810.04428#s4p0', '1810.04428#s0p2', '1810.04428#s3p4']`

### 12. `a712718e6596ba946f29a99838d82f95b9ebb1ce` — **wrong_distractor** (Truy hồi nhầm tài liệu nhiễu (không có tài liệu vàng))
- **Câu hỏi**: How big are improvements of small-scale unbalanced datasets when sentence representation is enhanced with topic information?
- **Đáp án chuẩn**: `['7.36% on accuracy and 9.69% on F1 score', 'it has 0.024 improvement in accuracy comparing to ELMO Only and  0.006 improvement in F1 score  comparing to ELMO Only too']` | **Dự đoán**: `Enhancing the sentence representation with topic information improves the performance on small-scale unbalanced training datasets by a large margin compared to baseline models.` (F1=0.07)
- **Gold docs**: `['1910.14076#fig1', '1910.14076#s4p2']` | **Context docs**: `['1910.14076#abs', '1910.14076#s4p3', '1910.14076#s3p3', '1910.14076#s7p0', '1910.14076#s3p2']`

### 13. `d01c51155e4719bf587d114bcd403b273c77246f` — **wrong_distractor** (Truy hồi nhầm tài liệu nhiễu (không có tài liệu vàng))
- **Câu hỏi**: What datasets are used for evaluation?
- **Đáp án chuẩn**: `['United Nations Parallel Corpus, IIT Bombay corpus, OpenSubtitles 2018']` | **Dự đoán**: `UD datasets.` (F1=0.00)
- **Gold docs**: `['2002.07306#s8p1']` | **Context docs**: `['2002.07306#fig6', '2002.07306#fig2', '2002.07306#s16p0', '2002.07306#fig4', '2002.07306#fig1']`

### 14. `1f07e837574519f2b696f3d6fa3230af0b931e5d` — **wrong_distractor** (Truy hồi nhầm tài liệu nhiễu (không có tài liệu vàng))
- **Câu hỏi**: Did they only experiment with one language pair?
- **Đáp án chuẩn**: `['yes']` | **Dự đoán**: `unknown` (F1=0.00)
- **Gold docs**: `['1608.01084#s9p0']` | **Context docs**: `['1608.01084#s11p1', '1608.01084#s9p2', '1608.01084#s13p0', '1608.01084#s2p1', '1608.01084#s10p0']`

### 15. `3e432d71512ffbd790a482c716e7079ee78ce732` — **wrong_distractor** (Truy hồi nhầm tài liệu nhiễu (không có tài liệu vàng))
- **Câu hỏi**: What datasets are used?
- **Đáp án chuẩn**: `['Custom dataset with user questions; set of documents, twitter posts and news articles, all related to finance.', 'a self-collected financial intents dataset in Portuguese']` | **Dự đoán**: `unknown` (F1=0.00)
- **Gold docs**: `['1705.01214#s12p62', '1705.01214#s12p64']` | **Context docs**: `['1705.01214#s14p5', '1705.01214#s12p2', '1705.01214#s9p38', '1705.01214#s3p18', '1705.01214#s1p3']`

### 16. `a9337636b52de375c852682a2561af2c1db5ec63` — **wrong_distractor** (Truy hồi nhầm tài liệu nhiễu (không có tài liệu vàng))
- **Câu hỏi**: Do they employ their indexing-based method to create a sample of a QA Wikipedia dataset?
- **Đáp án chuẩn**: `['yes', 'no']` | **Dự đoán**: `Yes, they present an indexing-based method for the creation of a silver-standard dataset for answer retrieval using the entire Wikipedia.` (F1=0.00)
- **Gold docs**: `['1801.02073#s3p2']` | **Context docs**: `['1801.02073#s3p0', '1801.02073#abs', '1801.02073#s0p2', '1801.02073#s6p0', '1801.02073#s7p0']`

### 17. `2ee715c7c6289669f11a79743a6b2b696073805d` — **wrong_distractor** (Truy hồi nhầm tài liệu nhiễu (không có tài liệu vàng))
- **Câu hỏi**: What baseline model is used?
- **Đáp án chuẩn**: `['For Article-Entity placement, they consider two baselines: the first one using only salience-based features, and the second baseline checks if the entity appears in the title of the article. \n\nFor Article-Section Placement, they consider two baselines: the first picks the section with the highest lexical similarity to the article, and the second one picks the most frequent section.', 'B1. The first baseline uses only the salience-based features by Dunietz and Gillick BIBREF11 ., B2. The second baseline assigns the value relevant to a pair INLINEFORM0 , if and only if INLINEFORM1 appears in the title of INLINEFORM2 .\n\n, S1: Pick the section from template INLINEFORM0 with the highest lexical similarity to INLINEFORM1 : S1 INLINEFORM2, S2: Place the news into the most frequent section in INLINEFORM0']` | **Dự đoán**: `Based on the provided context, the baseline models mentioned are S1, S2, and B1.` (F1=0.15)
- **Gold docs**: `['1703.10344#s11p0', '1703.10344#s11p1', '1703.10344#s11p2', '1703.10344#s11p3', '1703.10344#s5p18', '1703.10344#s5p19', '1703.10344#s5p20', '1703.10344#s5p21']` | **Context docs**: `['1703.10344#s7p1', '1703.10344#s11p6', '1703.10344#fig8', '1703.10344#s5p8', '1703.10344#s11p10']`

### 18. `d9b6c61fc6d29ad399d27b931b6cb7b1117b314a` — **wrong_distractor** (Truy hồi nhầm tài liệu nhiễu (không có tài liệu vàng))
- **Câu hỏi**: Where is a question generation model used?
- **Đáp án chuẩn**: `['The question generation model provides each candidate answer with a score by measuring semantic relevance between the question and the generated question based on the semantics of the candidate answer. ', 'framework consisting of both a question answering model and a question generation model']` | **Dự đoán**: `Unknown` (F1=0.00)
- **Gold docs**: `['1809.04267#s0p3']` | **Context docs**: `['1809.04267#s5p6', '1809.04267#s6p2', '1809.04267#s8p7', '1809.04267#s8p2', '1809.04267#s8p1']`

### 19. `37f8c034a14c7b4d0ab2e0ed1b827cc0eaa71ac6` — **wrong_distractor** (Truy hồi nhầm tài liệu nhiễu (không có tài liệu vàng))
- **Câu hỏi**: What metrics are used for evaluation?
- **Đáp án chuẩn**: `['translation probabilities, Labeled Attachment Scores (LAS)', 'accuracy, Labeled Attachment Scores (LAS)']` | **Dự đoán**: `Based on the provided context, the evaluation metrics used are UAS and LAS scores.` (F1=0.24)
- **Gold docs**: `['2002.07306#s10p0', '2002.07306#s13p0', '2002.07306#s14p0']` | **Context docs**: `['2002.07306#fig6', '2002.07306#fig2', '2002.07306#fig4', '2002.07306#fig1', '2002.07306#s6p0']`

### 20. `30e21f5bc1d2f80f422c56d62abca9cd3f2cd4a1` — **wrong_distractor** (Truy hồi nhầm tài liệu nhiễu (không có tài liệu vàng))
- **Câu hỏi**: How do they analyze contextual similaries across datasets?
- **Đáp án chuẩn**: `['They compare the tasks that the datasets are suitable for, average number of answer candidates per question, number of token types, average answer candidate lengths, average question lengths, question-answer word overlap.']` | **Dự đoán**: `unknown` (F1=0.00)
- **Gold docs**: `['1801.02073#s2p0', '1801.02073#s2p1']` | **Context docs**: `['1801.02073#s3p0', '1801.02073#fig4', '1801.02073#s0p2', '1801.02073#s3p2', '1801.02073#s2p2']`

## Phương pháp: `dense` (37/50 câu F1 < 0.5)

### 1. `d9b6c61fc6d29ad399d27b931b6cb7b1117b314a` — **wrong_distractor** (Truy hồi nhầm tài liệu nhiễu (không có tài liệu vàng))
- **Câu hỏi**: Where is a question generation model used?
- **Đáp án chuẩn**: `['The question generation model provides each candidate answer with a score by measuring semantic relevance between the question and the generated question based on the semantics of the candidate answer. ', 'framework consisting of both a question answering model and a question generation model']` | **Dự đoán**: `In knowledge-based machine reading comprehension.` (F1=0.00)
- **Gold docs**: `['1809.04267#s0p3']` | **Context docs**: `['1809.04267#s7p0', '1809.04267#s8p0', '1809.04267#fig4', '1809.04267#s2p2', '1809.04267#s8p1']`

### 2. `2ee715c7c6289669f11a79743a6b2b696073805d` — **constraint_or_hop_omission** (Bỏ sót điều kiện / thiếu bước suy luận (0 < evidence_recall < 1))
- **Câu hỏi**: What baseline model is used?
- **Đáp án chuẩn**: `['For Article-Entity placement, they consider two baselines: the first one using only salience-based features, and the second baseline checks if the entity appears in the title of the article. \n\nFor Article-Section Placement, they consider two baselines: the first picks the section with the highest lexical similarity to the article, and the second one picks the most frequent section.', 'B1. The first baseline uses only the salience-based features by Dunietz and Gillick BIBREF11 ., B2. The second baseline assigns the value relevant to a pair INLINEFORM0 , if and only if INLINEFORM1 appears in the title of INLINEFORM2 .\n\n, S1: Pick the section from template INLINEFORM0 with the highest lexical similarity to INLINEFORM1 : S1 INLINEFORM2, S2: Place the news into the most frequent section in INLINEFORM0']` | **Dự đoán**: `The baseline models used are B1 and B2 (as well as S1 and S2 for the ASP task).` (F1=0.20)
- **Gold docs**: `['1703.10344#s11p0', '1703.10344#s11p1', '1703.10344#s11p2', '1703.10344#s11p3', '1703.10344#s5p18', '1703.10344#s5p19', '1703.10344#s5p20', '1703.10344#s5p21']` | **Context docs**: `['1703.10344#s5p26', '1703.10344#s11p10', '1703.10344#s5p25', '1703.10344#s5p20', '1703.10344#s5p21']`

### 3. `3e432d71512ffbd790a482c716e7079ee78ce732` — **wrong_distractor** (Truy hồi nhầm tài liệu nhiễu (không có tài liệu vàng))
- **Câu hỏi**: What datasets are used?
- **Đáp án chuẩn**: `['Custom dataset with user questions; set of documents, twitter posts and news articles, all related to finance.', 'a self-collected financial intents dataset in Portuguese']` | **Dự đoán**: `Based on the provided context, the mentioned datasets are the Switchboard dataset and the sets of tasks for the Dialog State Tracking Challenge (DSTC).` (F1=0.17)
- **Gold docs**: `['1705.01214#s12p62', '1705.01214#s12p64']` | **Context docs**: `['1705.01214#s4p11', '1705.01214#s9p25', '1705.01214#s9p29', '1705.01214#s5p1', '1705.01214#s4p10']`

### 4. `37f8c034a14c7b4d0ab2e0ed1b827cc0eaa71ac6` — **wrong_distractor** (Truy hồi nhầm tài liệu nhiễu (không có tài liệu vàng))
- **Câu hỏi**: What metrics are used for evaluation?
- **Đáp án chuẩn**: `['translation probabilities, Labeled Attachment Scores (LAS)', 'accuracy, Labeled Attachment Scores (LAS)']` | **Dự đoán**: `Based on the provided context, the metrics used for evaluation are accuracy (for XLNI) and LAS score (for dependency parsing).` (F1=0.17)
- **Gold docs**: `['2002.07306#s10p0', '2002.07306#s13p0', '2002.07306#s14p0']` | **Context docs**: `['2002.07306#s17p1', '2002.07306#s11p1', '2002.07306#s2p2', '2002.07306#fig2', '2002.07306#s11p0']`

### 5. `30e21f5bc1d2f80f422c56d62abca9cd3f2cd4a1` — **wrong_distractor** (Truy hồi nhầm tài liệu nhiễu (không có tài liệu vàng))
- **Câu hỏi**: How do they analyze contextual similaries across datasets?
- **Đáp án chuẩn**: `['They compare the tasks that the datasets are suitable for, average number of answer candidates per question, number of token types, average answer candidate lengths, average question lengths, question-answer word overlap.']` | **Dự đoán**: `They perform a thorough intrinsic analysis regarding contextual similarities, question types, and answer categories.` (F1=0.19)
- **Gold docs**: `['1801.02073#s2p0', '1801.02073#s2p1']` | **Context docs**: `['1801.02073#s7p0', '1801.02073#s6p0', '1801.02073#s0p2', '1801.02073#s1p2', '1801.02073#s3p0']`

### 6. `326588b1de9ba0fd049ab37c907e6e5413e14acd` — **generation_or_hallucination** (Truy hồi đủ bằng chứng (evidence_all = 1) nhưng LLM trả lời sai / ảo giác)
- **Câu hỏi**: what state of the art methods did they compare with?
- **Đáp án chuẩn**: `['OpenNMT, PBMT-R, Hybrid, SBMT-SARI, Dress']` | **Dự đoán**: `They compared with Dress, which previously reported state-of-the-art results, as well as PBMT-R, Hybrid, and SBMT-SARI.` (F1=0.38)
- **Gold docs**: `['1810.04428#s5p4', '1810.04428#s5p5']` | **Context docs**: `['1810.04428#s5p7', '1810.04428#s5p3', '1810.04428#s5p6', '1810.04428#s5p4', '1810.04428#s5p5']`

### 7. `61a9ea36ddc37c60d1a51dabcfff9445a2225725` — **generation_or_hallucination** (Truy hồi đủ bằng chứng (evidence_all = 1) nhưng LLM trả lời sai / ảo giác)
- **Câu hỏi**: What news article sources are used?
- **Đáp án chuẩn**: `[' the news external references in Wikipedia']` | **Dự đoán**: `Online news sources and the online presence of major news outlets extracted from external references in Wikipedia.` (F1=0.48)
- **Gold docs**: `['1703.10344#s0p6']` | **Context docs**: `['1703.10344#s0p2', '1703.10344#abs', '1703.10344#s8p2', '1703.10344#s0p6', '1703.10344#s5p13']`

### 8. `cc850bc8245a7ae790e1f59014371d4f35cd46d7` — **wrong_distractor** (Truy hồi nhầm tài liệu nhiễu (không có tài liệu vàng))
- **Câu hỏi**: How do they determine the exact section to use the input article?
- **Đáp án chuẩn**: `['They use a multi-class classifier to determine the section it should be cited']` | **Dự đoán**: `They determine the correct section for a news article by considering overall fit to the sections in a given section template, which are based on entity classes.` (F1=0.24)
- **Gold docs**: `['1703.10344#s6p0', '1703.10344#s8p4']` | **Context docs**: `['1703.10344#s6p7', '1703.10344#s6p3', '1703.10344#s3p5', '1703.10344#s11p5', '1703.10344#s12p0']`

### 9. `7ae38f51243cb80b16a1df14872b72a1f8a2048f` — **wrong_distractor** (Truy hồi nhầm tài liệu nhiễu (không có tài liệu vàng))
- **Câu hỏi**: How do they demonstrate that this type of EEG has discriminative information about the intended articulatory movements responsible for speech?
- **Đáp án chuẩn**: `['we plot T-distributed Stochastic Neighbor Embedding (tSNE) corresponding to INLINEFORM0 and V/C classification tasks in Fig. FIGREF8 .']` | **Dự đoán**: `As they also show visually, they demonstrate that the speech imagery EEG possesses significant discriminative information about the intended articulatory movements responsible for natural speech synthesis.` (F1=0.00)
- **Gold docs**: `['1904.04358#fig2', '1904.04358#s9p2']` | **Context docs**: `['1904.04358#s0p2', '1904.04358#s1p0', '1904.04358#s0p1', '1904.04358#abs', '1904.04358#s10p0']`

### 10. `984fc3e726848f8f13dfe72b89e3770d00c3a1af` — **constraint_or_hop_omission** (Bỏ sót điều kiện / thiếu bước suy luận (0 < evidence_recall < 1))
- **Câu hỏi**: What features are used to represent the novelty of news articles to entity pages?
- **Đáp án chuẩn**: `['KL-divergences of language models for the news article and the already added news references', 'KL divergence between the language model of INLINEFORM5 and articles in INLINEFORM6']` | **Dự đoán**: `The novelty of news articles to an entity page is measured by the KL divergence between the language model of the news article and previous articles, combined with entity overlap, taking into account the entity's profile.` (F1=0.39)
- **Gold docs**: `['1703.10344#s5p14', '1703.10344#s5p15']` | **Context docs**: `['1703.10344#s5p6', '1703.10344#s5p4', '1703.10344#s1p5', '1703.10344#s5p15', '1703.10344#s12p0']`

### 11. `e8f969ffd637b82d04d3be28c51f0f3ca6b3883e` — **generation_or_hallucination** (Truy hồi đủ bằng chứng (evidence_all = 1) nhưng LLM trả lời sai / ảo giác)
- **Câu hỏi**: Which evaluation methods are used?
- **Đáp án chuẩn**: `['Quantitative evaluation methods using ROUGE, Recall, Precision and F1.', 'standard ROGUE metric, Recall, Precision and INLINEFORM0 scores for ROGUE-1,  INLINEFORM2 scores for ROGUE-2 and ROGUE-L']` | **Dự đoán**: `The evaluation methods used are the standard ROGUE metric and human evaluation.` (F1=0.32)
- **Gold docs**: `['1706.01678#s8p0']` | **Context docs**: `['1706.01678#s8p0', '1706.01678#s0p1', '1706.01678#s11p1', '1706.01678#s8p4', '1706.01678#s11p0']`

### 12. `a1dac888f63c9efaf159d9bdfde7c938636f07b1` — **generation_or_hallucination** (Truy hồi đủ bằng chứng (evidence_all = 1) nhưng LLM trả lời sai / ảo giác)
- **Câu hỏi**: what dataset is used in this paper?
- **Đáp án chuẩn**: `[' the same datasets as BIBREF7', 'same datasets as BIBREF7']` | **Dự đoán**: `The datasets used include the ScenicOrNot website dataset, the Natura 2000 dataset, CORINE land cover classes, SoilGrids, and datasets containing Flickr photos and tags.` (F1=0.08)
- **Gold docs**: `['1810.12091#s6p0', '1810.12091#s7p1', '1810.12091#s7p6']` | **Context docs**: `['1810.12091#s7p6', '1810.12091#s7p1', '1810.12091#s6p0', '1810.12091#s7p5', '1810.12091#s8p0']`

### 13. `c7b6e6cb997de1660fd24d31759fe6bb21c7863f` — **generation_or_hallucination** (Truy hồi đủ bằng chứng (evidence_all = 1) nhưng LLM trả lời sai / ảo giác)
- **Câu hỏi**: How many electrodes were used on the subject in EEG sessions?
- **Đáp án chuẩn**: `['1913 signals']` | **Dự đoán**: `unknown` (F1=0.00)
- **Gold docs**: `['1904.04358#s8p0']` | **Context docs**: `['1904.04358#s3p0', '1904.04358#s7p0', '1904.04358#s8p0', '1904.04358#s0p1', '1904.04358#abs']`

### 14. `a9a532399237b514c1227f2d6be8601474e669be` — **generation_or_hallucination** (Truy hồi đủ bằng chứng (evidence_all = 1) nhưng LLM trả lời sai / ảo giác)
- **Câu hỏi**: What existing dataset is re-examined and corrected for training?
- **Đáp án chuẩn**: `[' UM Inventory ']` | **Dự đoán**: `The training dataset UM Inventory, created by researchers from the University of Minnesota.` (F1=0.31)
- **Gold docs**: `['1910.14076#s1p1']` | **Context docs**: `['1910.14076#s7p0', '1910.14076#s1p1', '1910.14076#s1p2', '1910.14076#abs', '1910.14076#s0p2']`

### 15. `9c33b340aefbc1f15b6eb6fb3e23ee615ce5b570` — **wrong_distractor** (Truy hồi nhầm tài liệu nhiễu (không có tài liệu vàng))
- **Câu hỏi**: How was the spatial aspect of the EEG signal computed?
- **Đáp án chuẩn**: `['we use a CNN BIBREF19 , in particular a four-layered 2D CNN stacking two convolutional and two fully connected hidden layers.', 'They use four-layered 2D CNN and two fully connected hidden layers on the channel covariance matrix to compute the spatial aspect.']` | **Dự đoán**: `By computing the channel cross-covariance (CCV) between electrodes to encode their connectivity and joint variability.` (F1=0.18)
- **Gold docs**: `['1904.04358#s4p0']` | **Context docs**: `['1904.04358#s3p0', '1904.04358#abs', '1904.04358#s5p1', '1904.04358#s8p0', '1904.04358#s5p0']`

### 16. `ce2b921e4442a21555d65d8ce4ef7e3bde931dfc` — **wrong_distractor** (Truy hồi nhầm tài liệu nhiễu (không có tài liệu vàng))
- **Câu hỏi**: What languages are the model transferred to?
- **Đáp án chuẩn**: `['French (fr), Russian (ru), Arabic (ar), Chinese (zh), Hindi (hi), and Vietnamese (vi)']` | **Dự đoán**: `Other languages (or foreign languages).` (F1=0.00)
- **Gold docs**: `['2002.07306#s8p0']` | **Context docs**: `['2002.07306#s0p1', '2002.07306#abs', '2002.07306#s0p2', '2002.07306#s0p0', '2002.07306#s0p4']`

### 17. `dfca00be3284cc555a6a4eac4831471fb1f5875b` — **generation_or_hallucination** (Truy hồi đủ bằng chứng (evidence_all = 1) nhưng LLM trả lời sai / ảo giác)
- **Câu hỏi**: How big is dataset for testing?
- **Đáp án chuẩn**: `['30 terms, each term-sanse pair has around 15 samples for testing']` | **Dự đoán**: `The testing dataset is balanced and contains around 15 samples per term-sense pair on average (specifically 14.56 samples per pair on average, with a median of 15 samples) for a random selection of 30 terms.` (F1=0.37)
- **Gold docs**: `['1910.14076#s7p1']` | **Context docs**: `['1910.14076#s1p2', '1910.14076#s7p0', '1910.14076#s1p1', '1910.14076#s7p1', '1910.14076#s6p0']`

### 18. `3116453e35352a3a90ee5b12246dc7f2e60cfc59` — **generation_or_hallucination** (Truy hồi đủ bằng chứng (evidence_all = 1) nhưng LLM trả lời sai / ảo giác)
- **Câu hỏi**: To what baseline models is proposed model compared?
- **Đáp án chuẩn**: `['support vector machine classifier (SVM), logistic regression classifier (LR), Naive Bayes classifier (NB), random forest (RF), CNN, LSTM , LSTM-soft, LSTM-self']` | **Dự đoán**: `The proposed model is compared to traditional classifiers using TF-IDF features (SVM, LR, NB, RF) and neural baseline models (CNN, LSTM, LSTM-soft, LSTM-self).` (F1=0.38)
- **Gold docs**: `['1910.14076#s2p0', '1910.14076#s2p1']` | **Context docs**: `['1910.14076#s2p0', '1910.14076#s4p0', '1910.14076#s4p3', '1910.14076#s2p1', '1910.14076#s1p2']`

### 19. `b65a83a24fc66728451bb063cf6ec50134c8bfb0` — **wrong_distractor** (Truy hồi nhầm tài liệu nhiễu (không có tài liệu vàng))
- **Câu hỏi**: How are sentences selected from the summary graph?
- **Đáp án chuẩn**: `[' finding the important sentences from the story, extracting the key information from those sentences using their AMR graphs', ' Two methods: first is to simply pick initial few sentences,  second is to capture the relation between the two most important entities  (select the first sentence which contains both these entities).']` | **Dự đoán**: `unknown` (F1=0.00)
- **Gold docs**: `['1706.01678#s5p0', '1706.01678#s5p6']` | **Context docs**: `['1706.01678#s0p5', '1706.01678#s8p3', '1706.01678#s16p0', '1706.01678#s5p4', '1706.01678#s3p0']`

### 20. `6d4400f45bd97b812e946b8a682b018826e841f1` — **wrong_distractor** (Truy hồi nhầm tài liệu nhiễu (không có tài liệu vàng))
- **Câu hỏi**: Which methods are considered to find examples of biases and unwarranted inferences??
- **Đáp án chuẩn**: `['spot patterns by just looking at a collection of images, tag all descriptions with part-of-speech information, I applied Louvain clustering', 'Looking for adjectives marking the noun "baby" and also looking for most-common adjectives related to certain nouns using POS-tagging']` | **Dự đoán**: `The paper discusses methods to manually detect stereotypes, biases, and odd phrases.` (F1=0.14)
- **Gold docs**: `['1605.06083#s5p0', '1605.06083#s5p1', '1605.06083#s6p0']` | **Context docs**: `['1605.06083#s3p0', '1605.06083#s0p5', '1605.06083#s1p0', '1605.06083#s7p0', '1605.06083#s3p1']`

## Phương pháp: `hybrid` (35/50 câu F1 < 0.5)

### 1. `984fc3e726848f8f13dfe72b89e3770d00c3a1af` — **constraint_or_hop_omission** (Bỏ sót điều kiện / thiếu bước suy luận (0 < evidence_recall < 1))
- **Câu hỏi**: What features are used to represent the novelty of news articles to entity pages?
- **Đáp án chuẩn**: `['KL-divergences of language models for the news article and the already added news references', 'KL divergence between the language model of INLINEFORM5 and articles in INLINEFORM6']` | **Dự đoán**: `unknown` (F1=0.00)
- **Gold docs**: `['1703.10344#s5p14', '1703.10344#s5p15']` | **Context docs**: `['1703.10344#abs', '1703.10344#s1p5', '1703.10344#s5p14', '1703.10344#s12p0', '1703.10344#s0p4']`

### 2. `1f07e837574519f2b696f3d6fa3230af0b931e5d` — **wrong_distractor** (Truy hồi nhầm tài liệu nhiễu (không có tài liệu vàng))
- **Câu hỏi**: Did they only experiment with one language pair?
- **Đáp án chuẩn**: `['yes']` | **Dự đoán**: `unknown` (F1=0.00)
- **Gold docs**: `['1608.01084#s9p0']` | **Context docs**: `['1608.01084#s11p1', '1608.01084#s9p2', '1608.01084#s12p1', '1608.01084#s14p2', '1608.01084#fig0']`

### 3. `cc608df2884e1e82679f663ed9d9d67a4b6c03f3` — **generation_or_hallucination** (Truy hồi đủ bằng chứng (evidence_all = 1) nhưng LLM trả lời sai / ảo giác)
- **Câu hỏi**: What evaluation metrics did look at?
- **Đáp án chuẩn**: `['precision, recall, F1 and accuracy', 'Response time, resource consumption (memory, CPU, network bandwidth), precision, recall, F1, accuracy.']` | **Dự đoán**: `Based on the provided context, the metrics collected include the time taken to answer an utterance and resource consumption metrics such as memory, CPU, network bandwidth (or network), and disk.` (F1=0.37)
- **Gold docs**: `['1705.01214#fig15', '1705.01214#s14p0']` | **Context docs**: `['1705.01214#s14p0', '1705.01214#s14p36', '1705.01214#s12p3', '1705.01214#fig15', '1705.01214#s13p1']`

### 4. `3116453e35352a3a90ee5b12246dc7f2e60cfc59` — **wrong_distractor** (Truy hồi nhầm tài liệu nhiễu (không có tài liệu vàng))
- **Câu hỏi**: To what baseline models is proposed model compared?
- **Đáp án chuẩn**: `['support vector machine classifier (SVM), logistic regression classifier (LR), Naive Bayes classifier (NB), random forest (RF), CNN, LSTM , LSTM-soft, LSTM-self']` | **Dự đoán**: `The proposed model is compared to a comprehensive set of baseline models, including traditional models (such as the Naïve Bayesian classifier using TF-IDF features) and neural models (such as an LSTM with self-attention model).` (F1=0.08)
- **Gold docs**: `['1910.14076#s2p0', '1910.14076#s2p1']` | **Context docs**: `['1910.14076#s5p0', '1910.14076#s4p0', '1910.14076#s4p3', '1910.14076#s4p2', '1910.14076#s0p2']`

### 5. `61a9ea36ddc37c60d1a51dabcfff9445a2225725` — **wrong_distractor** (Truy hồi nhầm tài liệu nhiễu (không có tài liệu vàng))
- **Câu hỏi**: What news article sources are used?
- **Đáp án chuẩn**: `[' the news external references in Wikipedia']` | **Dự đoán**: `Online news sources and major news outlets.` (F1=0.17)
- **Gold docs**: `['1703.10344#s0p6']` | **Context docs**: `['1703.10344#s0p3', '1703.10344#abs', '1703.10344#s0p2', '1703.10344#s8p2', '1703.10344#s5p12']`

### 6. `3e432d71512ffbd790a482c716e7079ee78ce732` — **constraint_or_hop_omission** (Bỏ sót điều kiện / thiếu bước suy luận (0 < evidence_recall < 1))
- **Câu hỏi**: What datasets are used?
- **Đáp án chuẩn**: `['Custom dataset with user questions; set of documents, twitter posts and news articles, all related to finance.', 'a self-collected financial intents dataset in Portuguese']` | **Dự đoán**: `The Switchboard dataset and the set of tasks for the Dialog State Tracking Challenge (DSTC).` (F1=0.28)
- **Gold docs**: `['1705.01214#s12p62', '1705.01214#s12p64']` | **Context docs**: `['1705.01214#s4p11', '1705.01214#s12p62', '1705.01214#s9p25', '1705.01214#s4p6', '1705.01214#s6p22']`

### 7. `30e21f5bc1d2f80f422c56d62abca9cd3f2cd4a1` — **wrong_distractor** (Truy hồi nhầm tài liệu nhiễu (không có tài liệu vàng))
- **Câu hỏi**: How do they analyze contextual similaries across datasets?
- **Đáp án chuẩn**: `['They compare the tasks that the datasets are suitable for, average number of answer candidates per question, number of token types, average answer candidate lengths, average question lengths, question-answer word overlap.']` | **Dự đoán**: `They analyze contextual similarities intrinsically, along with question types and answer categories.` (F1=0.20)
- **Gold docs**: `['1801.02073#s2p0', '1801.02073#s2p1']` | **Context docs**: `['1801.02073#abs', '1801.02073#s0p2', '1801.02073#s1p2', '1801.02073#s7p0', '1801.02073#s3p0']`

### 8. `dfca00be3284cc555a6a4eac4831471fb1f5875b` — **generation_or_hallucination** (Truy hồi đủ bằng chứng (evidence_all = 1) nhưng LLM trả lời sai / ảo giác)
- **Câu hỏi**: How big is dataset for testing?
- **Đáp án chuẩn**: `['30 terms, each term-sanse pair has around 15 samples for testing']` | **Dự đoán**: `The testing dataset is a balanced dataset containing around 15 samples for each term-sense pair (on average 14.56 samples per pair with a median of 15), covering a random selection of 30 terms.` (F1=0.45)
- **Gold docs**: `['1910.14076#s7p1']` | **Context docs**: `['1910.14076#s1p2', '1910.14076#s7p1', '1910.14076#s7p0', '1910.14076#abs', '1910.14076#s1p1']`

### 9. `a6a48de63c1928238b37c2a01c924b852fe752f8` — **constraint_or_hop_omission** (Bỏ sót điều kiện / thiếu bước suy luận (0 < evidence_recall < 1))
- **Câu hỏi**: Which other methods do they compare with?
- **Đáp án chuẩn**: `['Lead-3, Lead-1-AMR', 'Lead-3 model,  Lead-1-AMR, BIBREF0 ']` | **Dự đoán**: `Based on the provided context, they compare with previous AMR-based summarization methods (referenced as BIBREF0).` (F1=0.11)
- **Gold docs**: `['1706.01678#s7p1', '1706.01678#s7p4', '1706.01678#s8p3']` | **Context docs**: `['1706.01678#s8p0', '1706.01678#s0p2', '1706.01678#s8p3', '1706.01678#s0p1', '1706.01678#s5p6']`

### 10. `e431661f17347607c3d3d9764928385a8f3d9650` — **constraint_or_hop_omission** (Bỏ sót điều kiện / thiếu bước suy luận (0 < evidence_recall < 1))
- **Câu hỏi**: By how much did they improve?
- **Đáp án chuẩn**: `['They decrease MAE in 0.34']` | **Dự đoán**: `Adding the additional features improved the scores by several points.` (F1=0.00)
- **Gold docs**: `['1707.03569#fig3', '1707.03569#s1p2', '1707.03569#s2p10', '1707.03569#s2p3', '1707.03569#s2p6']` | **Context docs**: `['1707.03569#s2p11', '1707.03569#s3p0', '1707.03569#s2p9', '1707.03569#s2p12', '1707.03569#s2p3']`

### 11. `2275b0e195cd9cb25f50c5c570da97a4cce5dca8` — **generation_or_hallucination** (Truy hồi đủ bằng chứng (evidence_all = 1) nhưng LLM trả lời sai / ảo giác)
- **Câu hỏi**: How is the model transferred to other languages?
- **Đáp án chuẩn**: `['Build a bilingual language model,   learn the target language specific parameters starting from a pretrained English LM , fine-tune both English and target model to obtain the bilingual LM.']` | **Dự đoán**: `By learning target language specific parameters (word embeddings) while keeping the encoder layers of the pre-trained English LM fixed, and then fine-tuning both the English and target models using monolingual data.` (F1=0.42)
- **Gold docs**: `['2002.07306#s0p2']` | **Context docs**: `['2002.07306#s0p2', '2002.07306#abs', '2002.07306#s0p0', '2002.07306#s6p0', '2002.07306#s18p0']`

### 12. `c7b6e6cb997de1660fd24d31759fe6bb21c7863f` — **generation_or_hallucination** (Truy hồi đủ bằng chứng (evidence_all = 1) nhưng LLM trả lời sai / ảo giác)
- **Câu hỏi**: How many electrodes were used on the subject in EEG sessions?
- **Đáp án chuẩn**: `['1913 signals']` | **Dự đoán**: `unknown` (F1=0.00)
- **Gold docs**: `['1904.04358#s8p0']` | **Context docs**: `['1904.04358#s3p0', '1904.04358#abs', '1904.04358#s8p0', '1904.04358#s9p3', '1904.04358#s10p0']`

### 13. `6d4400f45bd97b812e946b8a682b018826e841f1` — **wrong_distractor** (Truy hồi nhầm tài liệu nhiễu (không có tài liệu vàng))
- **Câu hỏi**: Which methods are considered to find examples of biases and unwarranted inferences??
- **Đáp án chuẩn**: `['spot patterns by just looking at a collection of images, tag all descriptions with part-of-speech information, I applied Louvain clustering', 'Looking for adjectives marking the noun "baby" and also looking for most-common adjectives related to certain nouns using POS-tagging']` | **Dự đoán**: `Methods to find examples of these include analyzing the data in order to detect biases as discussed in the paper.` (F1=0.06)
- **Gold docs**: `['1605.06083#s5p0', '1605.06083#s5p1', '1605.06083#s6p0']` | **Context docs**: `['1605.06083#abs', '1605.06083#s0p5', '1605.06083#s3p0', '1605.06083#s1p0', '1605.06083#s8p0']`

### 14. `26c2e1eb12143d985e4fb50543cf0d1eb4395e67` — **wrong_distractor** (Truy hồi nhầm tài liệu nhiễu (không có tài liệu vàng))
- **Câu hỏi**: What biases are found in the dataset?
- **Đáp án chuẩn**: `['Ethnic bias', 'adjectives are used to create “more narrow labels [or subtypes] for individuals who do not fit with general social category expectations”']` | **Dự đoán**: `The dataset contains linguistic bias and unwarranted inferences resulting from stereotypes and prejudices.` (F1=0.14)
- **Gold docs**: `['1605.06083#s2p2', '1605.06083#s5p0', '1605.06083#s5p2']` | **Context docs**: `['1605.06083#abs', '1605.06083#s8p0', '1605.06083#s0p5', '1605.06083#s2p3', '1605.06083#s7p0']`

### 15. `a1dac888f63c9efaf159d9bdfde7c938636f07b1` — **constraint_or_hop_omission** (Bỏ sót điều kiện / thiếu bước suy luận (0 < evidence_recall < 1))
- **Câu hỏi**: what dataset is used in this paper?
- **Đáp án chuẩn**: `[' the same datasets as BIBREF7', 'same datasets as BIBREF7']` | **Dự đoán**: `Based on the provided context, the datasets used include structured environmental data (including nine numerical features and 180 categorical features like CORINE land cover classes and SoilGrids soil types), georeferenced Flickr photos/tags, and the Natura 2000 dataset.` (F1=0.05)
- **Gold docs**: `['1810.12091#s6p0', '1810.12091#s7p1', '1810.12091#s7p6']` | **Context docs**: `['1810.12091#s6p0', '1810.12091#s3p0', '1810.12091#s11p0', '1810.12091#s7p1', '1810.12091#s7p0']`

### 16. `45a5961a4e1d1c22874c4918e5c98bd3c0a670b3` — **generation_or_hallucination** (Truy hồi đủ bằng chứng (evidence_all = 1) nhưng LLM trả lời sai / ảo giác)
- **Câu hỏi**: How many question types do they find in the datasets analyzed?
- **Đáp án chuẩn**: `['seven ', '7']` | **Dự đoán**: `Based on the provided context, seven question types are grouped deterministically from the lexicons.` (F1=0.15)
- **Gold docs**: `['1801.02073#s2p2']` | **Context docs**: `['1801.02073#s2p2', '1801.02073#abs', '1801.02073#s0p1', '1801.02073#s2p0', '1801.02073#s1p2']`

### 17. `9c33b340aefbc1f15b6eb6fb3e23ee615ce5b570` — **generation_or_hallucination** (Truy hồi đủ bằng chứng (evidence_all = 1) nhưng LLM trả lời sai / ảo giác)
- **Câu hỏi**: How was the spatial aspect of the EEG signal computed?
- **Đáp án chuẩn**: `['we use a CNN BIBREF19 , in particular a four-layered 2D CNN stacking two convolutional and two fully connected hidden layers.', 'They use four-layered 2D CNN and two fully connected hidden layers on the channel covariance matrix to compute the spatial aspect.']` | **Dự đoán**: `By computing the channel cross-covariance of the EEG electrodes to form positive, semi-definite matrices that encode the connectivity of the electrodes.` (F1=0.11)
- **Gold docs**: `['1904.04358#s4p0']` | **Context docs**: `['1904.04358#abs', '1904.04358#s0p1', '1904.04358#s3p0', '1904.04358#s5p0', '1904.04358#s4p0']`

### 18. `2ee715c7c6289669f11a79743a6b2b696073805d` — **constraint_or_hop_omission** (Bỏ sót điều kiện / thiếu bước suy luận (0 < evidence_recall < 1))
- **Câu hỏi**: What baseline model is used?
- **Đáp án chuẩn**: `['For Article-Entity placement, they consider two baselines: the first one using only salience-based features, and the second baseline checks if the entity appears in the title of the article. \n\nFor Article-Section Placement, they consider two baselines: the first picks the section with the highest lexical similarity to the article, and the second one picks the most frequent section.', 'B1. The first baseline uses only the salience-based features by Dunietz and Gillick BIBREF11 ., B2. The second baseline assigns the value relevant to a pair INLINEFORM0 , if and only if INLINEFORM1 appears in the title of INLINEFORM2 .\n\n, S1: Pick the section from template INLINEFORM0 with the highest lexical similarity to INLINEFORM1 : S1 INLINEFORM2, S2: Place the news into the most frequent section in INLINEFORM0']` | **Dự đoán**: `Based on the provided context, the baseline models mentioned are B1 (using only salience-based features) and S1 and S2 for the ASP task.` (F1=0.24)
- **Gold docs**: `['1703.10344#s11p0', '1703.10344#s11p1', '1703.10344#s11p2', '1703.10344#s11p3', '1703.10344#s5p18', '1703.10344#s5p19', '1703.10344#s5p20', '1703.10344#s5p21']` | **Context docs**: `['1703.10344#s5p20', '1703.10344#s11p10', '1703.10344#s5p24', '1703.10344#s11p6', '1703.10344#s5p29']`

### 19. `a712718e6596ba946f29a99838d82f95b9ebb1ce` — **constraint_or_hop_omission** (Bỏ sót điều kiện / thiếu bước suy luận (0 < evidence_recall < 1))
- **Câu hỏi**: How big are improvements of small-scale unbalanced datasets when sentence representation is enhanced with topic information?
- **Đáp án chuẩn**: `['7.36% on accuracy and 9.69% on F1 score', 'it has 0.024 improvement in accuracy comparing to ELMO Only and  0.006 improvement in F1 score  comparing to ELMO Only too']` | **Dự đoán**: `Enhancing the sentence representation with topic information improves performance on small-scale unbalanced training datasets by a large margin compared to baseline models.` (F1=0.07)
- **Gold docs**: `['1910.14076#fig1', '1910.14076#s4p2']` | **Context docs**: `['1910.14076#abs', '1910.14076#s4p2', '1910.14076#s4p3', '1910.14076#s8p0', '1910.14076#s3p3']`

### 20. `f9f59c171531c452bd2767dc332dc74cadee5120` — **generation_or_hallucination** (Truy hồi đủ bằng chứng (evidence_all = 1) nhưng LLM trả lời sai / ảo giác)
- **Câu hỏi**: How many subjects does the EEG data come from?
- **Đáp án chuẩn**: `['14', '14 participants']` | **Dự đoán**: `The EEG data comes from 14 individuals (or subjects).` (F1=0.22)
- **Gold docs**: `['1904.04358#s7p0']` | **Context docs**: `['1904.04358#s10p0', '1904.04358#s9p3', '1904.04358#s8p0', '1904.04358#abs', '1904.04358#s7p0']`

## Phương pháp: `raptor` (38/50 câu F1 < 0.5)

### 1. `30e21f5bc1d2f80f422c56d62abca9cd3f2cd4a1` — **wrong_distractor** (Truy hồi nhầm tài liệu nhiễu (không có tài liệu vàng))
- **Câu hỏi**: How do they analyze contextual similaries across datasets?
- **Đáp án chuẩn**: `['They compare the tasks that the datasets are suitable for, average number of answer candidates per question, number of token types, average answer candidate lengths, average question lengths, question-answer word overlap.']` | **Dự đoán**: `unknown` (F1=0.00)
- **Gold docs**: `['1801.02073#s2p0', '1801.02073#s2p1']` | **Context docs**: `['1801.02073#s7p0', '1801.02073#s6p0', '1801.02073#s0p2', '1801.02073#s1p2', '1801.02073#s3p0']`

### 2. `a9a532399237b514c1227f2d6be8601474e669be` — **generation_or_hallucination** (Truy hồi đủ bằng chứng (evidence_all = 1) nhưng LLM trả lời sai / ảo giác)
- **Câu hỏi**: What existing dataset is re-examined and corrected for training?
- **Đáp án chuẩn**: `[' UM Inventory ']` | **Dự đoán**: `The Training Dataset UM Inventory (created by researchers from the University of Minnesota).` (F1=0.31)
- **Gold docs**: `['1910.14076#s1p1']` | **Context docs**: `['1910.14076#s1p1', '1910.14076#s7p0', '1910.14076#abs', '1910.14076#s7p1', '1910.14076#s1p2']`

### 3. `b65a83a24fc66728451bb063cf6ec50134c8bfb0` — **generation_or_hallucination** (Truy hồi đủ bằng chứng (evidence_all = 1) nhưng LLM trả lời sai / ảo giác)
- **Câu hỏi**: How are sentences selected from the summary graph?
- **Đáp án chuẩn**: `[' finding the important sentences from the story, extracting the key information from those sentences using their AMR graphs', ' Two methods: first is to simply pick initial few sentences,  second is to capture the relation between the two most important entities  (select the first sentence which contains both these entities).']` | **Dự đoán**: `unknown` (F1=0.00)
- **Gold docs**: `['1706.01678#s5p0', '1706.01678#s5p6']` | **Context docs**: `['1706.01678#s0p5', '1706.01678#s5p0', '1706.01678#s5p6', '1706.01678#s5p3', '1706.01678#s5p8', '1706.01678#s5p1', '1706.01678#s5p7', '1706.01678#s5p2', '1706.01678#s8p3', '1706.01678#s16p0', '1706.01678#s5p4']`

### 4. `7ae38f51243cb80b16a1df14872b72a1f8a2048f` — **wrong_distractor** (Truy hồi nhầm tài liệu nhiễu (không có tài liệu vàng))
- **Câu hỏi**: How do they demonstrate that this type of EEG has discriminative information about the intended articulatory movements responsible for speech?
- **Đáp án chuẩn**: `['we plot T-distributed Stochastic Neighbor Embedding (tSNE) corresponding to INLINEFORM0 and V/C classification tasks in Fig. FIGREF8 .']` | **Dự đoán**: `As they also show visually, their work demonstrates that speech imagery EEG possesses significant discriminative information about the intended articulatory movements responsible for natural speech synthesis.` (F1=0.00)
- **Gold docs**: `['1904.04358#fig2', '1904.04358#s9p2']` | **Context docs**: `['1904.04358#s0p2', '1904.04358#s1p0', '1904.04358#abs', '1904.04358#s0p1', '1904.04358#s0p0', '1904.04358#s2p0', '1904.04358#s10p0']`

### 5. `984fc3e726848f8f13dfe72b89e3770d00c3a1af` — **generation_or_hallucination** (Truy hồi đủ bằng chứng (evidence_all = 1) nhưng LLM trả lời sai / ảo giác)
- **Câu hỏi**: What features are used to represent the novelty of news articles to entity pages?
- **Đáp án chuẩn**: `['KL-divergences of language models for the news article and the already added news references', 'KL divergence between the language model of INLINEFORM5 and articles in INLINEFORM6']` | **Dự đoán**: `The novelty of a news article is measured using the KL divergence between the language model of the news article and existing articles, combined with entity overlap, alongside features of entity authority, news authority, and novelty that measure relations between entities, the entity and the news article, and competing news articles.` (F1=0.29)
- **Gold docs**: `['1703.10344#s5p14', '1703.10344#s5p15']` | **Context docs**: `['1703.10344#s5p6', '1703.10344#s5p4', '1703.10344#s5p15', '1703.10344#s5p14', '1703.10344#s5p1', '1703.10344#s5p7', '1703.10344#s5p2', '1703.10344#s5p17', '1703.10344#s11p3', '1703.10344#s1p5']`

### 6. `dd76130ec5fac477123fe8880472d03fbafddef6` — **constraint_or_hop_omission** (Bỏ sót điều kiện / thiếu bước suy luận (0 < evidence_recall < 1))
- **Câu hỏi**: What is the state of the art described in the paper?
- **Đáp án chuẩn**: `['ELIZA,  PARRY, A.L.I.C.E., Cleverbot']` | **Dự đoán**: `The state of the art on conversational systems is discussed from three perspectives: types of interactions, types of architecture, and types of context reasoning, accompanied by a comparative table.` (F1=0.00)
- **Gold docs**: `['1705.01214#s2p0', '1705.01214#s2p1', '1705.01214#s2p2', '1705.01214#s2p3', '1705.01214#s2p4']` | **Context docs**: `['1705.01214#s1p7', '1705.01214#s2p0', '1705.01214#s0p6', '1705.01214#s4p15', '1705.01214#s4p22', '1705.01214#s3p4', '1705.01214#s3p12', '1705.01214#s16p0', '1705.01214#s14p4', '1705.01214#s14p34', '1705.01214#s14p21', '1705.01214#s14p16', '1705.01214#s15p2', '1705.01214#s14p31', '1705.01214#s14p26', '1705.01214#s14p11', '1705.01214#s9p38']`

### 7. `37f8c034a14c7b4d0ab2e0ed1b827cc0eaa71ac6` — **wrong_distractor** (Truy hồi nhầm tài liệu nhiễu (không có tài liệu vàng))
- **Câu hỏi**: What metrics are used for evaluation?
- **Đáp án chuẩn**: `['translation probabilities, Labeled Attachment Scores (LAS)', 'accuracy, Labeled Attachment Scores (LAS)']` | **Dự đoán**: `Accuracy and LAS (Labeled Attachment Score), as well as UAS (Unlabeled Attachment Score).` (F1=0.44)
- **Gold docs**: `['2002.07306#s10p0', '2002.07306#s13p0', '2002.07306#s14p0']` | **Context docs**: `['2002.07306#s17p1', '2002.07306#fig2', '2002.07306#fig6', '2002.07306#fig5', '2002.07306#fig4', '2002.07306#s11p1', '2002.07306#s0p4', '2002.07306#fig1', '2002.07306#s8p3', '2002.07306#s12p0', '2002.07306#s2p2']`

### 8. `26c2e1eb12143d985e4fb50543cf0d1eb4395e67` — **constraint_or_hop_omission** (Bỏ sót điều kiện / thiếu bước suy luận (0 < evidence_recall < 1))
- **Câu hỏi**: What biases are found in the dataset?
- **Đáp án chuẩn**: `['Ethnic bias', 'adjectives are used to create “more narrow labels [or subtypes] for individuals who do not fit with general social category expectations”']` | **Dự đoán**: `The dataset exhibits linguistic bias, unwarranted inferences, stereotyping, and systematic differences in ethnicity marking.` (F1=0.13)
- **Gold docs**: `['1605.06083#s2p2', '1605.06083#s5p0', '1605.06083#s5p2']` | **Context docs**: `['1605.06083#s3p1', '1605.06083#s3p6', '1605.06083#s2p1', '1605.06083#abs', '1605.06083#fig0', '1605.06083#fig1', '1605.06083#s5p2', '1605.06083#s8p0']`

### 9. `cc850bc8245a7ae790e1f59014371d4f35cd46d7` — **wrong_distractor** (Truy hồi nhầm tài liệu nhiễu (không có tài liệu vàng))
- **Câu hỏi**: How do they determine the exact section to use the input article?
- **Đáp án chuẩn**: `['They use a multi-class classifier to determine the section it should be cited']` | **Dự đoán**: `They determine the correct section by taking into account relevant pairs and finding the correct section for the article in the entity (or its profile), formalised in an article–section placement task.` (F1=0.16)
- **Gold docs**: `['1703.10344#s6p0', '1703.10344#s8p4']` | **Context docs**: `['1703.10344#s6p7', '1703.10344#s6p3', '1703.10344#s3p5', '1703.10344#s4p1', '1703.10344#s11p5']`

### 10. `9b4dc790e4ff49562992aae4fad3a38621fadd8b` — **generation_or_hallucination** (Truy hồi đủ bằng chứng (evidence_all = 1) nhưng LLM trả lời sai / ảo giác)
- **Câu hỏi**: what are the existing approaches?
- **Đáp án chuẩn**: `['BOW-Tags, BOW-KL(Tags), BOW-All, GloVe']` | **Dự đoán**: `Existing approaches include simply concatenating feature vectors from photo-sharing metadata and traditional scientific resources, as well as methods using principal component analysis, stacked autoencoders, combining geographic coordinates with word embeddings, and using word embedding models (such as the Skip-gram model) to learn Point-of-Interest representations.` (F1=0.00)
- **Gold docs**: `['1810.12091#s9p0']` | **Context docs**: `['1810.12091#s9p0', '1810.12091#s5p6', '1810.12091#s10p0', '1810.12091#s2p2', '1810.12091#s2p0', '1810.12091#s2p1', '1810.12091#s7p0', '1810.12091#s3p0', '1810.12091#s2p3', '1810.12091#abs', '1810.12091#s7p4', '1810.12091#s0p4', '1810.12091#s10p1', '1810.12091#s12p0', '1810.12091#s11p0', '1810.12091#fig0', '1810.12091#fig1', '1810.12091#s1p0', '1810.12091#s0p3', '1810.12091#s1p2', '1810.12091#s8p0', '1810.12091#s5p3', '1810.12091#s5p2', '1810.12091#s5p8', '1810.12091#s1p1', '1810.12091#s4p1', '1810.12091#s5p7', '1810.12091#s10p2', '1810.12091#fig2', '1810.12091#s0p2']`

### 11. `57f23dfc264feb62f45d9a9e24c60bd73d7fe563` — **constraint_or_hop_omission** (Bỏ sót điều kiện / thiếu bước suy luận (0 < evidence_recall < 1))
- **Câu hỏi**: what is the size of the augmented dataset?
- **Đáp án chuẩn**: `['609']` | **Dự đoán**: `unknown` (F1=0.00)
- **Gold docs**: `['1811.12254#fig0', '1811.12254#fig3', '1811.12254#s1p1', '1811.12254#s3p1', '1811.12254#s7p2']` | **Context docs**: `['1811.12254#s9p0', '1811.12254#abs', '1811.12254#s5p1', '1811.12254#s8p1', '1811.12254#s9p1', '1811.12254#s7p2', '1811.12254#s9p2', '1811.12254#s13p0', '1811.12254#s6p5', '1811.12254#s12p1', '1811.12254#s12p0', '1811.12254#fig3', '1811.12254#fig0', '1811.12254#fig4', '1811.12254#s1p1', '1811.12254#s6p1', '1811.12254#fig2', '1811.12254#s11p0', '1811.12254#s0p3', '1811.12254#s6p4', '1811.12254#s8p3']`

### 12. `f9aa055bf73185ba939dfb03454384810eb17ad1` — **wrong_distractor** (Truy hồi nhầm tài liệu nhiễu (không có tài liệu vàng))
- **Câu hỏi**: How much training data from the non-English language is used by the system?
- **Đáp án chuẩn**: `['No data. Pretrained model is used.']` | **Dự đoán**: `unknown` (F1=0.00)
- **Gold docs**: `['2002.07306#s0p2']` | **Context docs**: `['2002.07306#s0p1', '2002.07306#abs', '2002.07306#s11p0', '2002.07306#s11p2', '2002.07306#s11p1', '2002.07306#s17p1', '2002.07306#s17p0']`

### 13. `d01c51155e4719bf587d114bcd403b273c77246f` — **wrong_distractor** (Truy hồi nhầm tài liệu nhiễu (không có tài liệu vàng))
- **Câu hỏi**: What datasets are used for evaluation?
- **Đáp án chuẩn**: `['United Nations Parallel Corpus, IIT Bombay corpus, OpenSubtitles 2018']` | **Dự đoán**: `The XNLI dataset and Universal Dependencies v2.4.` (F1=0.00)
- **Gold docs**: `['2002.07306#s8p1']` | **Context docs**: `['2002.07306#s8p3', '2002.07306#fig2', '2002.07306#fig6', '2002.07306#fig4', '2002.07306#fig5', '2002.07306#fig1', '2002.07306#s0p4', '2002.07306#s12p0', '2002.07306#s16p1']`

### 14. `3ddff6b707767c3dd54d7104fe88b628765cae58` — **wrong_distractor** (Truy hồi nhầm tài liệu nhiễu (không có tài liệu vàng))
- **Câu hỏi**: which datasets did they experiment with?
- **Đáp án chuẩn**: `['Universal Dependencies v1.2 treebanks for the following 16 languages: Bulgarian, Croatian, Czech, Danish, English, French, German,\nIndonesian, Italian, Norwegian, Persian, Polish, Portuguese, Slovenian, Spanish, and Swedish', 'Universal Dependencies v1.2 treebanks BIBREF21 , hereafter UD1.2']` | **Dự đoán**: `Datasets covering 16 languages, including UD1.2 corpora and a variant of the French TreeBank (as well as the multilingual dataset from the SPMRL parsing shared task).` (F1=0.17)
- **Gold docs**: `['1606.03676#s2p0', '1606.03676#s2p1']` | **Context docs**: `['1606.03676#abs', '1606.03676#s5p0', '1606.03676#s4p0', '1606.03676#s6p1', '1606.03676#s6p2', '1606.03676#s1p3', '1606.03676#s1p2']`

### 15. `6d4400f45bd97b812e946b8a682b018826e841f1` — **constraint_or_hop_omission** (Bỏ sót điều kiện / thiếu bước suy luận (0 < evidence_recall < 1))
- **Câu hỏi**: Which methods are considered to find examples of biases and unwarranted inferences??
- **Đáp án chuẩn**: `['spot patterns by just looking at a collection of images, tag all descriptions with part-of-speech information, I applied Louvain clustering', 'Looking for adjectives marking the noun "baby" and also looking for most-common adjectives related to certain nouns using POS-tagging']` | **Dự đoán**: `Manual methods such as a browser-based annotation tool, part-of-speech tagging for adjectives and nouns, and leveraging Flickr30K Entities with coreference annotations and Louvain clustering are considered to find examples of biases and unwarranted inferences.` (F1=0.20)
- **Gold docs**: `['1605.06083#s5p0', '1605.06083#s5p1', '1605.06083#s6p0']` | **Context docs**: `['1605.06083#s0p5', '1605.06083#s1p0', '1605.06083#s2p3', '1605.06083#s2p0', '1605.06083#s2p2', '1605.06083#s3p0', '1605.06083#s7p0', '1605.06083#s8p1', '1605.06083#s6p0', '1605.06083#s4p0']`

### 16. `f9f59c171531c452bd2767dc332dc74cadee5120` — **generation_or_hallucination** (Truy hồi đủ bằng chứng (evidence_all = 1) nhưng LLM trả lời sai / ảo giác)
- **Câu hỏi**: How many subjects does the EEG data come from?
- **Đáp án chuẩn**: `['14', '14 participants']` | **Dự đoán**: `The EEG data comes from 14 participants (or individuals).` (F1=0.40)
- **Gold docs**: `['1904.04358#s7p0']` | **Context docs**: `['1904.04358#s7p0', '1904.04358#s8p0', '1904.04358#s3p0', '1904.04358#abs', '1904.04358#s9p3', '1904.04358#s8p1', '1904.04358#s0p1']`

### 17. `77c34f1033702278f7f044806c1eba0c6ecb8b04` — **wrong_distractor** (Truy hồi nhầm tài liệu nhiễu (không có tài liệu vàng))
- **Câu hỏi**: Do they report results only on English data?
- **Đáp án chuẩn**: `['yes']` | **Dự đoán**: `unknown` (F1=0.00)
- **Gold docs**: `['1703.10344#fig0', '1703.10344#fig1', '1703.10344#s0p1', '1703.10344#s0p6', '1703.10344#s8p0', '1703.10344#s8p1', '1703.10344#s8p2']` | **Context docs**: `['1703.10344#s5p28', '1703.10344#s5p27', '1703.10344#s5p25', '1703.10344#s1p2', '1703.10344#s0p0']`

### 18. `ce2b921e4442a21555d65d8ce4ef7e3bde931dfc` — **wrong_distractor** (Truy hồi nhầm tài liệu nhiễu (không có tài liệu vàng))
- **Câu hỏi**: What languages are the model transferred to?
- **Đáp án chuẩn**: `['French (fr), Russian (ru), Arabic (ar), Chinese (zh), Hindi (hi), and Vietnamese (vi)']` | **Dự đoán**: `Other languages (or foreign languages).` (F1=0.00)
- **Gold docs**: `['2002.07306#s8p0']` | **Context docs**: `['2002.07306#s0p1', '2002.07306#abs', '2002.07306#s0p2', '2002.07306#s0p0', '2002.07306#s0p4']`

### 19. `a712718e6596ba946f29a99838d82f95b9ebb1ce` — **wrong_distractor** (Truy hồi nhầm tài liệu nhiễu (không có tài liệu vàng))
- **Câu hỏi**: How big are improvements of small-scale unbalanced datasets when sentence representation is enhanced with topic information?
- **Đáp án chuẩn**: `['7.36% on accuracy and 9.69% on F1 score', 'it has 0.024 improvement in accuracy comparing to ELMO Only and  0.006 improvement in F1 score  comparing to ELMO Only too']` | **Dự đoán**: `Enhancing the sentence representation with topic information improves the performance on small-scale unbalanced training datasets by a large margin.` (F1=0.08)
- **Gold docs**: `['1910.14076#fig1', '1910.14076#s4p2']` | **Context docs**: `['1910.14076#abs', '1910.14076#s7p0', '1910.14076#s7p1', '1910.14076#s1p1', '1910.14076#s1p2', '1910.14076#s0p2', '1910.14076#s0p1', '1910.14076#s3p2', '1910.14076#s5p0', '1910.14076#s0p0', '1910.14076#fig0']`

### 20. `2ee715c7c6289669f11a79743a6b2b696073805d` — **constraint_or_hop_omission** (Bỏ sót điều kiện / thiếu bước suy luận (0 < evidence_recall < 1))
- **Câu hỏi**: What baseline model is used?
- **Đáp án chuẩn**: `['For Article-Entity placement, they consider two baselines: the first one using only salience-based features, and the second baseline checks if the entity appears in the title of the article. \n\nFor Article-Section Placement, they consider two baselines: the first picks the section with the highest lexical similarity to the article, and the second one picks the most frequent section.', 'B1. The first baseline uses only the salience-based features by Dunietz and Gillick BIBREF11 ., B2. The second baseline assigns the value relevant to a pair INLINEFORM0 , if and only if INLINEFORM1 appears in the title of INLINEFORM2 .\n\n, S1: Pick the section from template INLINEFORM0 with the highest lexical similarity to INLINEFORM1 : S1 INLINEFORM2, S2: Place the news into the most frequent section in INLINEFORM0']` | **Dự đoán**: `Based on the provided context, the baseline models mentioned are baseline B1 and baseline methods S1 and S2.` (F1=0.20)
- **Gold docs**: `['1703.10344#s11p0', '1703.10344#s11p1', '1703.10344#s11p2', '1703.10344#s11p3', '1703.10344#s5p18', '1703.10344#s5p19', '1703.10344#s5p20', '1703.10344#s5p21']` | **Context docs**: `['1703.10344#s5p20', '1703.10344#s5p5', '1703.10344#s5p29', '1703.10344#s1p5', '1703.10344#s5p26', '1703.10344#s11p10', '1703.10344#s11p6', '1703.10344#s11p9', '1703.10344#s5p25']`

## Phương pháp: `raptor_hybrid` (37/50 câu F1 < 0.5)

### 1. `d9b6c61fc6d29ad399d27b931b6cb7b1117b314a` — **wrong_distractor** (Truy hồi nhầm tài liệu nhiễu (không có tài liệu vàng))
- **Câu hỏi**: Where is a question generation model used?
- **Đáp án chuẩn**: `['The question generation model provides each candidate answer with a score by measuring semantic relevance between the question and the generated question based on the semantics of the candidate answer. ', 'framework consisting of both a question answering model and a question generation model']` | **Dự đoán**: `Unknown` (F1=0.00)
- **Gold docs**: `['1809.04267#s0p3']` | **Context docs**: `['1809.04267#s7p0', '1809.04267#s8p7', '1809.04267#s2p2', '1809.04267#s8p1', '1809.04267#s2p0', '1809.04267#s15p1', '1809.04267#s4p1']`

### 2. `3e432d71512ffbd790a482c716e7079ee78ce732` — **wrong_distractor** (Truy hồi nhầm tài liệu nhiễu (không có tài liệu vàng))
- **Câu hỏi**: What datasets are used?
- **Đáp án chuẩn**: `['Custom dataset with user questions; set of documents, twitter posts and news articles, all related to finance.', 'a self-collected financial intents dataset in Portuguese']` | **Dự đoán**: `unknown` (F1=0.00)
- **Gold docs**: `['1705.01214#s12p62', '1705.01214#s12p64']` | **Context docs**: `['1705.01214#s5p1', '1705.01214#s6p9', '1705.01214#s6p20', '1705.01214#s6p16', '1705.01214#s9p29', '1705.01214#s4p6', '1705.01214#s4p10', '1705.01214#s0p4', '1705.01214#s3p1', '1705.01214#s0p3', '1705.01214#s7p0', '1705.01214#s3p3', '1705.01214#s2p4', '1705.01214#s0p2', '1705.01214#s3p8', '1705.01214#fig3', '1705.01214#s3p19', '1705.01214#fig2', '1705.01214#s3p2']`

### 3. `a1dac888f63c9efaf159d9bdfde7c938636f07b1` — **constraint_or_hop_omission** (Bỏ sót điều kiện / thiếu bước suy luận (0 < evidence_recall < 1))
- **Câu hỏi**: what dataset is used in this paper?
- **Đáp án chuẩn**: `[' the same datasets as BIBREF7', 'same datasets as BIBREF7']` | **Dự đoán**: `The datasets used in this paper are the Natura 2000 dataset and the ScenicOrNot crowdsourced dataset.` (F1=0.12)
- **Gold docs**: `['1810.12091#s6p0', '1810.12091#s7p1', '1810.12091#s7p6']` | **Context docs**: `['1810.12091#s7p6', '1810.12091#s7p1', '1810.12091#s5p4', '1810.12091#s8p0', '1810.12091#s2p0', '1810.12091#s2p2', '1810.12091#s3p0', '1810.12091#s5p1', '1810.12091#s9p0', '1810.12091#s1p0', '1810.12091#s0p1', '1810.12091#s5p10', '1810.12091#s5p9', '1810.12091#s0p3', '1810.12091#s5p0', '1810.12091#s5p5', '1810.12091#s3p1', '1810.12091#s2p1', '1810.12091#s0p0', '1810.12091#s0p4', '1810.12091#s2p3', '1810.12091#fig1', '1810.12091#s7p0', '1810.12091#s10p1', '1810.12091#fig0', '1810.12091#s11p0', '1810.12091#s12p0', '1810.12091#abs', '1810.12091#s7p4']`

### 4. `ce2b921e4442a21555d65d8ce4ef7e3bde931dfc` — **wrong_distractor** (Truy hồi nhầm tài liệu nhiễu (không có tài liệu vàng))
- **Câu hỏi**: What languages are the model transferred to?
- **Đáp án chuẩn**: `['French (fr), Russian (ru), Arabic (ar), Chinese (zh), Hindi (hi), and Vietnamese (vi)']` | **Dự đoán**: `Other languages (or foreign languages).` (F1=0.00)
- **Gold docs**: `['2002.07306#s8p0']` | **Context docs**: `['2002.07306#s0p1', '2002.07306#s0p2', '2002.07306#abs', '2002.07306#s6p0', '2002.07306#s17p0']`

### 5. `61a9ea36ddc37c60d1a51dabcfff9445a2225725` — **generation_or_hallucination** (Truy hồi đủ bằng chứng (evidence_all = 1) nhưng LLM trả lời sai / ảo giác)
- **Câu hỏi**: What news article sources are used?
- **Đáp án chuẩn**: `[' the news external references in Wikipedia']` | **Dự đoán**: `Online news sources from major news outlets.` (F1=0.17)
- **Gold docs**: `['1703.10344#s0p6']` | **Context docs**: `['1703.10344#s0p2', '1703.10344#abs', '1703.10344#s0p3', '1703.10344#s8p2', '1703.10344#s0p6', '1703.10344#s12p1', '1703.10344#s7p4', '1703.10344#s0p4', '1703.10344#s8p0', '1703.10344#s1p4', '1703.10344#s1p0', '1703.10344#s0p1', '1703.10344#s7p1']`

### 6. `cc608df2884e1e82679f663ed9d9d67a4b6c03f3` — **generation_or_hallucination** (Truy hồi đủ bằng chứng (evidence_all = 1) nhưng LLM trả lời sai / ảo giác)
- **Câu hỏi**: What evaluation metrics did look at?
- **Đáp án chuẩn**: `['precision, recall, F1 and accuracy', 'Response time, resource consumption (memory, CPU, network bandwidth), precision, recall, F1, accuracy.']` | **Dự đoán**: `Based on the provided context, the evaluation metrics collected include the time taken to answer an utterance and resource consumption metrics such as memory, CPU, network bandwidth, and disk.` (F1=0.38)
- **Gold docs**: `['1705.01214#fig15', '1705.01214#s14p0']` | **Context docs**: `['1705.01214#s14p0', '1705.01214#s14p38', '1705.01214#s14p39', '1705.01214#s14p36', '1705.01214#s14p41', '1705.01214#s14p40', '1705.01214#s14p42', '1705.01214#s1p5', '1705.01214#s13p1', '1705.01214#fig15']`

### 7. `3ddff6b707767c3dd54d7104fe88b628765cae58` — **wrong_distractor** (Truy hồi nhầm tài liệu nhiễu (không có tài liệu vàng))
- **Câu hỏi**: which datasets did they experiment with?
- **Đáp án chuẩn**: `['Universal Dependencies v1.2 treebanks for the following 16 languages: Bulgarian, Croatian, Czech, Danish, English, French, German,\nIndonesian, Italian, Norwegian, Persian, Polish, Portuguese, Slovenian, Spanish, and Swedish', 'Universal Dependencies v1.2 treebanks BIBREF21 , hereafter UD1.2']` | **Dự đoán**: `Datasets covering 16 languages (specifically UD1.2 corpora).` (F1=0.14)
- **Gold docs**: `['1606.03676#s2p0', '1606.03676#s2p1']` | **Context docs**: `['1606.03676#s5p0', '1606.03676#abs', '1606.03676#s4p0', '1606.03676#s6p1', '1606.03676#s6p2', '1606.03676#s4p1', '1606.03676#s5p1', '1606.03676#s6p0', '1606.03676#fig3', '1606.03676#fig2', '1606.03676#s5p2']`

### 8. `6d4400f45bd97b812e946b8a682b018826e841f1` — **wrong_distractor** (Truy hồi nhầm tài liệu nhiễu (không có tài liệu vàng))
- **Câu hỏi**: Which methods are considered to find examples of biases and unwarranted inferences??
- **Đáp án chuẩn**: `['spot patterns by just looking at a collection of images, tag all descriptions with part-of-speech information, I applied Louvain clustering', 'Looking for adjectives marking the noun "baby" and also looking for most-common adjectives related to certain nouns using POS-tagging']` | **Dự đoán**: `Methods to manually detect stereotypes, biases, and odd phrases, as well as methods to analyze the data to detect biases.` (F1=0.11)
- **Gold docs**: `['1605.06083#s5p0', '1605.06083#s5p1', '1605.06083#s6p0']` | **Context docs**: `['1605.06083#s0p5', '1605.06083#s3p0', '1605.06083#s7p0', '1605.06083#s1p0', '1605.06083#s2p3', '1605.06083#s2p0', '1605.06083#s2p2']`

### 9. `984fc3e726848f8f13dfe72b89e3770d00c3a1af` — **constraint_or_hop_omission** (Bỏ sót điều kiện / thiếu bước suy luận (0 < evidence_recall < 1))
- **Câu hỏi**: What features are used to represent the novelty of news articles to entity pages?
- **Đáp án chuẩn**: `['KL-divergences of language models for the news article and the already added news references', 'KL divergence between the language model of INLINEFORM5 and articles in INLINEFORM6']` | **Dự đoán**: `Based on the provided context, novelty is measured by the KL divergence between the language model of the news article and previous articles, combined with the entity overlap, where the novelty value is given by the minimal divergence value.` (F1=0.37)
- **Gold docs**: `['1703.10344#s5p14', '1703.10344#s5p15']` | **Context docs**: `['1703.10344#s1p5', '1703.10344#s5p15', '1703.10344#s1p2', '1703.10344#s12p0']`

### 10. `37edc25e39515ffc2d92115d2fcd9e6ceb18898b` — **constraint_or_hop_omission** (Bỏ sót điều kiện / thiếu bước suy luận (0 < evidence_recall < 1))
- **Câu hỏi**: What was the baseline?
- **Đáp án chuẩn**: `['SVMs, LR, BIBREF2', 'SVM INLINEFORM0, SVM INLINEFORM1, LR INLINEFORM2, MaxEnt']` | **Dự đoán**: `The baseline systems consist of Support Vector Machines (SVMs), Logistic Regressions (LRs), and unigram-based nbow+ representations.` (F1=0.11)
- **Gold docs**: `['1707.03569#fig3', '1707.03569#s2p10', '1707.03569#s2p6', '1707.03569#s2p8']` | **Context docs**: `['1707.03569#s2p12', '1707.03569#s2p11', '1707.03569#s2p10', '1707.03569#s2p3', '1707.03569#s2p5', '1707.03569#s2p7', '1707.03569#s2p6', '1707.03569#s1p2']`

### 11. `e6583c60b13b87fc37af75ffc975e7e316d4f4e0` — **generation_or_hallucination** (Truy hồi đủ bằng chứng (evidence_all = 1) nhưng LLM trả lời sai / ảo giác)
- **Câu hỏi**: What data was presented to the subjects to elicit event-related responses?
- **Đáp án chuẩn**: `['7 phonemic/syllabic ( /iy/, /piy/, /tiy/, /diy/, /uw/, /m/, /n/ ) as well as 4 words(pat, pot, knew and gnaw)', 'KARA ONE BIBREF17 , composed of multimodal data for stimulus-based, imagined and articulated speech state corresponding to 7 phonemic/syllabic ( /iy/, /piy/, /tiy/, /diy/, /uw/, /m/, /n/ ) as well as 4 words(pat, pot, knew and gnaw)']` | **Dự đoán**: `unknown` (F1=0.00)
- **Gold docs**: `['1904.04358#s7p0']` | **Context docs**: `['1904.04358#s7p0', '1904.04358#s0p1', '1904.04358#s0p2', '1904.04358#s8p0', '1904.04358#s0p0', '1904.04358#s2p0']`

### 12. `77c34f1033702278f7f044806c1eba0c6ecb8b04` — **wrong_distractor** (Truy hồi nhầm tài liệu nhiễu (không có tài liệu vàng))
- **Câu hỏi**: Do they report results only on English data?
- **Đáp án chuẩn**: `['yes']` | **Dự đoán**: `unknown` (F1=0.00)
- **Gold docs**: `['1703.10344#fig0', '1703.10344#fig1', '1703.10344#s0p1', '1703.10344#s0p6', '1703.10344#s8p0', '1703.10344#s8p1', '1703.10344#s8p2']` | **Context docs**: `['1703.10344#s5p28', '1703.10344#s5p27', '1703.10344#s5p18', '1703.10344#s10p0', '1703.10344#s5p25']`

### 13. `1f07e837574519f2b696f3d6fa3230af0b931e5d` — **generation_or_hallucination** (Truy hồi đủ bằng chứng (evidence_all = 1) nhưng LLM trả lời sai / ảo giác)
- **Câu hỏi**: Did they only experiment with one language pair?
- **Đáp án chuẩn**: `['yes']` | **Dự đoán**: `Yes, they constructed a Chinese-to-English SMT system to evaluate the reordering approaches.` (F1=0.00)
- **Gold docs**: `['1608.01084#s9p0']` | **Context docs**: `['1608.01084#s9p2', '1608.01084#s9p0', '1608.01084#s9p3', '1608.01084#s9p1', '1608.01084#s9p5', '1608.01084#s0p0', '1608.01084#s13p0', '1608.01084#s14p2', '1608.01084#fig0']`

### 14. `a712718e6596ba946f29a99838d82f95b9ebb1ce` — **wrong_distractor** (Truy hồi nhầm tài liệu nhiễu (không có tài liệu vàng))
- **Câu hỏi**: How big are improvements of small-scale unbalanced datasets when sentence representation is enhanced with topic information?
- **Đáp án chuẩn**: `['7.36% on accuracy and 9.69% on F1 score', 'it has 0.024 improvement in accuracy comparing to ELMO Only and  0.006 improvement in F1 score  comparing to ELMO Only too']` | **Dự đoán**: `Enhancing the sentence representation with topic information improves the performance on small-scale unbalanced training datasets by a large margin compared to a number of baseline models.` (F1=0.07)
- **Gold docs**: `['1910.14076#fig1', '1910.14076#s4p2']` | **Context docs**: `['1910.14076#abs', '1910.14076#s0p2', '1910.14076#s0p1', '1910.14076#s3p2', '1910.14076#s5p0', '1910.14076#s0p0', '1910.14076#fig0', '1910.14076#s7p0', '1910.14076#s4p3', '1910.14076#s7p1', '1910.14076#s1p1', '1910.14076#s1p2']`

### 15. `2ee715c7c6289669f11a79743a6b2b696073805d` — **constraint_or_hop_omission** (Bỏ sót điều kiện / thiếu bước suy luận (0 < evidence_recall < 1))
- **Câu hỏi**: What baseline model is used?
- **Đáp án chuẩn**: `['For Article-Entity placement, they consider two baselines: the first one using only salience-based features, and the second baseline checks if the entity appears in the title of the article. \n\nFor Article-Section Placement, they consider two baselines: the first picks the section with the highest lexical similarity to the article, and the second one picks the most frequent section.', 'B1. The first baseline uses only the salience-based features by Dunietz and Gillick BIBREF11 ., B2. The second baseline assigns the value relevant to a pair INLINEFORM0 , if and only if INLINEFORM1 appears in the title of INLINEFORM2 .\n\n, S1: Pick the section from template INLINEFORM0 with the highest lexical similarity to INLINEFORM1 : S1 INLINEFORM2, S2: Place the news into the most frequent section in INLINEFORM0']` | **Dự đoán**: `The baseline models include baseline B1 (which uses only salience-based features), baseline B2, and baseline S1 and S2 (for the Article-Section Placement task).` (F1=0.32)
- **Gold docs**: `['1703.10344#s11p0', '1703.10344#s11p1', '1703.10344#s11p2', '1703.10344#s11p3', '1703.10344#s5p18', '1703.10344#s5p19', '1703.10344#s5p20', '1703.10344#s5p21']` | **Context docs**: `['1703.10344#s5p20', '1703.10344#s5p5', '1703.10344#s5p29', '1703.10344#s1p5', '1703.10344#s11p6', '1703.10344#s5p26', '1703.10344#s5p25', '1703.10344#s11p7', '1703.10344#s11p5', '1703.10344#s5p23', '1703.10344#s11p10', '1703.10344#s11p9']`

### 16. `fb1227b3681c69f60eb0539e16c5a8cd784177a7` — **constraint_or_hop_omission** (Bỏ sót điều kiện / thiếu bước suy luận (0 < evidence_recall < 1))
- **Câu hỏi**: What features are used to represent the salience and relative authority of entities?
- **Đáp án chuẩn**: `['Salience features positional features, occurrence frequency and the internal POS structure of the entity and the sentence it occurs in.\nThe relative authority of entity features:   comparative relevance of the news article to the different entities occurring in it.', 'positional features, occurrence frequency, internal POS structure of the entity and the sentence it occurs in, relative entity frequency, centrality measures like PageRank ']` | **Dự đoán**: `Frequent features to measure salience include entity frequency in a document, positioning of an entity, grammatical function, and internal entity structure (such as POS tags and head nouns). Relative authority is computed based on how popular or noteworthy an entity is in the real world compared to other entities in the news article.` (F1=0.47)
- **Gold docs**: `['1703.10344#s5p5', '1703.10344#s5p6', '1703.10344#s5p9']` | **Context docs**: `['1703.10344#s5p29', '1703.10344#s1p5', '1703.10344#s5p5', '1703.10344#s5p20', '1703.10344#s0p4', '1703.10344#s5p12', '1703.10344#s5p8', '1703.10344#s5p11']`

### 17. `e431661f17347607c3d3d9764928385a8f3d9650` — **wrong_distractor** (Truy hồi nhầm tài liệu nhiễu (không có tài liệu vàng))
- **Câu hỏi**: By how much did they improve?
- **Đáp án chuẩn**: `['They decrease MAE in 0.34']` | **Dự đoán**: `unknown` (F1=0.00)
- **Gold docs**: `['1707.03569#fig3', '1707.03569#s1p2', '1707.03569#s2p10', '1707.03569#s2p3', '1707.03569#s2p6']` | **Context docs**: `['1707.03569#s2p9', '1707.03569#s0p3', '1707.03569#s3p0', '1707.03569#s0p2', '1707.03569#abs', '1707.03569#s2p0', '1707.03569#s1p0', '1707.03569#s2p11']`

### 18. `a6a48de63c1928238b37c2a01c924b852fe752f8` — **wrong_distractor** (Truy hồi nhầm tài liệu nhiễu (không có tài liệu vàng))
- **Câu hỏi**: Which other methods do they compare with?
- **Đáp án chuẩn**: `['Lead-3, Lead-1-AMR', 'Lead-3 model,  Lead-1-AMR, BIBREF0 ']` | **Dự đoán**: `Lead-1 and Lead-1-AMR models.` (F1=0.33)
- **Gold docs**: `['1706.01678#s7p1', '1706.01678#s7p4', '1706.01678#s8p3']` | **Context docs**: `['1706.01678#s11p2', '1706.01678#s8p0', '1706.01678#s8p4', '1706.01678#s0p1', '1706.01678#s0p2']`

### 19. `c7b6e6cb997de1660fd24d31759fe6bb21c7863f` — **generation_or_hallucination** (Truy hồi đủ bằng chứng (evidence_all = 1) nhưng LLM trả lời sai / ảo giác)
- **Câu hỏi**: How many electrodes were used on the subject in EEG sessions?
- **Đáp án chuẩn**: `['1913 signals']` | **Dự đoán**: `unknown` (F1=0.00)
- **Gold docs**: `['1904.04358#s8p0']` | **Context docs**: `['1904.04358#s3p0', '1904.04358#s8p0', '1904.04358#abs', '1904.04358#s9p3', '1904.04358#s8p1', '1904.04358#s0p1']`

### 20. `3116453e35352a3a90ee5b12246dc7f2e60cfc59` — **constraint_or_hop_omission** (Bỏ sót điều kiện / thiếu bước suy luận (0 < evidence_recall < 1))
- **Câu hỏi**: To what baseline models is proposed model compared?
- **Đáp án chuẩn**: `['support vector machine classifier (SVM), logistic regression classifier (LR), Naive Bayes classifier (NB), random forest (RF), CNN, LSTM , LSTM-soft, LSTM-self']` | **Dự đoán**: `The proposed model is compared to traditional models using TF-IDF features (such as the Naïve Bayesian classifier) and deep baseline models (including an LSTM with self-attention model and Doc2vec-initialized deep models).` (F1=0.08)
- **Gold docs**: `['1910.14076#s2p0', '1910.14076#s2p1']` | **Context docs**: `['1910.14076#s4p0', '1910.14076#s2p0', '1910.14076#abs', '1910.14076#s4p3', '1910.14076#s0p2']`

## Phương pháp: `raptor_traversal` (38/50 câu F1 < 0.5)

### 1. `a6a48de63c1928238b37c2a01c924b852fe752f8` — **constraint_or_hop_omission** (Bỏ sót điều kiện / thiếu bước suy luận (0 < evidence_recall < 1))
- **Câu hỏi**: Which other methods do they compare with?
- **Đáp án chuẩn**: `['Lead-3, Lead-1-AMR', 'Lead-3 model,  Lead-1-AMR, BIBREF0 ']` | **Dự đoán**: `Based on the provided context, they compare with previous AMR-based summarization methods (bibref0) and models like Lead-1 and Lead-1-AMR.` (F1=0.18)
- **Gold docs**: `['1706.01678#s7p1', '1706.01678#s7p4', '1706.01678#s8p3']` | **Context docs**: `['1706.01678#s8p0', '1706.01678#s16p0', '1706.01678#s8p2', '1706.01678#s17p0', '1706.01678#s7p0', '1706.01678#abs', '1706.01678#s0p7', '1706.01678#s3p0', '1706.01678#s7p2', '1706.01678#s0p5', '1706.01678#s11p2', '1706.01678#s8p3', '1706.01678#s8p4', '1706.01678#s11p1', '1706.01678#s11p0', '1706.01678#s11p3', '1706.01678#s15p0', '1706.01678#s12p0']`

### 2. `57f23dfc264feb62f45d9a9e24c60bd73d7fe563` — **constraint_or_hop_omission** (Bỏ sót điều kiện / thiếu bước suy luận (0 < evidence_recall < 1))
- **Câu hỏi**: what is the size of the augmented dataset?
- **Đáp án chuẩn**: `['609']` | **Dự đoán**: `unknown` (F1=0.00)
- **Gold docs**: `['1811.12254#fig0', '1811.12254#fig3', '1811.12254#s1p1', '1811.12254#s3p1', '1811.12254#s7p2']` | **Context docs**: `['1811.12254#s9p0', '1811.12254#abs', '1811.12254#s5p1', '1811.12254#s8p1', '1811.12254#s9p1', '1811.12254#s7p2', '1811.12254#s9p2', '1811.12254#s13p0', '1811.12254#s6p5', '1811.12254#s12p1', '1811.12254#s12p0', '1811.12254#fig3', '1811.12254#fig0', '1811.12254#fig4', '1811.12254#s1p1', '1811.12254#s6p1', '1811.12254#fig2', '1811.12254#s11p0']`

### 3. `45a5961a4e1d1c22874c4918e5c98bd3c0a670b3` — **generation_or_hallucination** (Truy hồi đủ bằng chứng (evidence_all = 1) nhưng LLM trả lời sai / ảo giác)
- **Câu hỏi**: How many question types do they find in the datasets analyzed?
- **Đáp án chuẩn**: `['seven ', '7']` | **Dự đoán**: `They find seven question types in the datasets analyzed.` (F1=0.22)
- **Gold docs**: `['1801.02073#s2p2']` | **Context docs**: `['1801.02073#s0p1', '1801.02073#s0p2', '1801.02073#s4p0', '1801.02073#s3p0', '1801.02073#s2p2', '1801.02073#abs', '1801.02073#s6p0', '1801.02073#s2p3', '1801.02073#s1p0', '1801.02073#fig4', '1801.02073#fig2', '1801.02073#fig3']`

### 4. `1f07e837574519f2b696f3d6fa3230af0b931e5d` — **generation_or_hallucination** (Truy hồi đủ bằng chứng (evidence_all = 1) nhưng LLM trả lời sai / ảo giác)
- **Câu hỏi**: Did they only experiment with one language pair?
- **Đáp án chuẩn**: `['yes']` | **Dự đoán**: `Yes, they constructed a Chinese-to-English SMT system.` (F1=0.00)
- **Gold docs**: `['1608.01084#s9p0']` | **Context docs**: `['1608.01084#s9p2', '1608.01084#s9p0', '1608.01084#s9p3', '1608.01084#s9p1', '1608.01084#s9p5', '1608.01084#s0p0', '1608.01084#s3p6', '1608.01084#s3p3', '1608.01084#s8p2', '1608.01084#s7p4', '1608.01084#s3p5', '1608.01084#s11p0', '1608.01084#s7p8', '1608.01084#fig1', '1608.01084#s8p1', '1608.01084#s7p6', '1608.01084#s3p4', '1608.01084#s8p3']`

### 5. `d01c51155e4719bf587d114bcd403b273c77246f` — **wrong_distractor** (Truy hồi nhầm tài liệu nhiễu (không có tài liệu vàng))
- **Câu hỏi**: What datasets are used for evaluation?
- **Đáp án chuẩn**: `['United Nations Parallel Corpus, IIT Bombay corpus, OpenSubtitles 2018']` | **Dự đoán**: `The XNLI dataset and Universal Dependencies v2.4 treebanks are used for evaluation.` (F1=0.00)
- **Gold docs**: `['2002.07306#s8p1']` | **Context docs**: `['2002.07306#s8p3', '2002.07306#fig2', '2002.07306#fig6', '2002.07306#fig4', '2002.07306#fig5', '2002.07306#fig1', '2002.07306#s0p4', '2002.07306#s12p0']`

### 6. `fb1227b3681c69f60eb0539e16c5a8cd784177a7` — **constraint_or_hop_omission** (Bỏ sót điều kiện / thiếu bước suy luận (0 < evidence_recall < 1))
- **Câu hỏi**: What features are used to represent the salience and relative authority of entities?
- **Đáp án chuẩn**: `['Salience features positional features, occurrence frequency and the internal POS structure of the entity and the sentence it occurs in.\nThe relative authority of entity features:   comparative relevance of the news article to the different entities occurring in it.', 'positional features, occurrence frequency, internal POS structure of the entity and the sentence it occurs in, relative entity frequency, centrality measures like PageRank ']` | **Dự đoán**: `unknown` (F1=0.00)
- **Gold docs**: `['1703.10344#s5p5', '1703.10344#s5p6', '1703.10344#s5p9']` | **Context docs**: `['1703.10344#s5p1', '1703.10344#s5p9', '1703.10344#s5p10', '1703.10344#s5p3', '1703.10344#s5p13', '1703.10344#s0p4', '1703.10344#s1p5', '1703.10344#s5p12', '1703.10344#s5p8', '1703.10344#s5p11']`

### 7. `f9aa055bf73185ba939dfb03454384810eb17ad1` — **wrong_distractor** (Truy hồi nhầm tài liệu nhiễu (không có tài liệu vàng))
- **Câu hỏi**: How much training data from the non-English language is used by the system?
- **Đáp án chuẩn**: `['No data. Pretrained model is used.']` | **Dự đoán**: `unknown` (F1=0.00)
- **Gold docs**: `['2002.07306#s0p2']` | **Context docs**: `['2002.07306#s0p1', '2002.07306#abs', '2002.07306#s11p0', '2002.07306#s11p2', '2002.07306#s11p1', '2002.07306#s8p2', '2002.07306#s8p0', '2002.07306#s13p3', '2002.07306#s7p0', '2002.07306#s19p0', '2002.07306#s0p3', '2002.07306#s14p0', '2002.07306#s16p0', '2002.07306#s0p5']`

### 8. `a9a532399237b514c1227f2d6be8601474e669be` — **generation_or_hallucination** (Truy hồi đủ bằng chứng (evidence_all = 1) nhưng LLM trả lời sai / ảo giác)
- **Câu hỏi**: What existing dataset is re-examined and corrected for training?
- **Đáp án chuẩn**: `[' UM Inventory ']` | **Dự đoán**: `The UM Inventory BIBREF5 dataset (created by researchers from the University of Minnesota).` (F1=0.31)
- **Gold docs**: `['1910.14076#s1p1']` | **Context docs**: `['1910.14076#s1p1', '1910.14076#s7p0', '1910.14076#abs', '1910.14076#s7p1', '1910.14076#s1p2', '1910.14076#s0p2', '1910.14076#s0p1', '1910.14076#s5p0', '1910.14076#s3p2', '1910.14076#s0p0', '1910.14076#fig0']`

### 9. `e6583c60b13b87fc37af75ffc975e7e316d4f4e0` — **generation_or_hallucination** (Truy hồi đủ bằng chứng (evidence_all = 1) nhưng LLM trả lời sai / ảo giác)
- **Câu hỏi**: What data was presented to the subjects to elicit event-related responses?
- **Đáp án chuẩn**: `['7 phonemic/syllabic ( /iy/, /piy/, /tiy/, /diy/, /uw/, /m/, /n/ ) as well as 4 words(pat, pot, knew and gnaw)', 'KARA ONE BIBREF17 , composed of multimodal data for stimulus-based, imagined and articulated speech state corresponding to 7 phonemic/syllabic ( /iy/, /piy/, /tiy/, /diy/, /uw/, /m/, /n/ ) as well as 4 words(pat, pot, knew and gnaw)']` | **Dự đoán**: `unknown` (F1=0.00)
- **Gold docs**: `['1904.04358#s7p0']` | **Context docs**: `['1904.04358#s7p0', '1904.04358#s0p1', '1904.04358#s0p2', '1904.04358#s1p0', '1904.04358#s10p0', '1904.04358#abs', '1904.04358#s6p0']`

### 10. `37f8c034a14c7b4d0ab2e0ed1b827cc0eaa71ac6` — **wrong_distractor** (Truy hồi nhầm tài liệu nhiễu (không có tài liệu vàng))
- **Câu hỏi**: What metrics are used for evaluation?
- **Đáp án chuẩn**: `['translation probabilities, Labeled Attachment Scores (LAS)', 'accuracy, Labeled Attachment Scores (LAS)']` | **Dự đoán**: `LAS and UAS (for dependency parsing), and accuracy.` (F1=0.31)
- **Gold docs**: `['2002.07306#s10p0', '2002.07306#s13p0', '2002.07306#s14p0']` | **Context docs**: `['2002.07306#fig2', '2002.07306#fig6', '2002.07306#fig5', '2002.07306#fig4', '2002.07306#s11p1', '2002.07306#s0p4', '2002.07306#fig1', '2002.07306#s8p3', '2002.07306#s12p0', '2002.07306#s11p0']`

### 11. `9c33b340aefbc1f15b6eb6fb3e23ee615ce5b570` — **generation_or_hallucination** (Truy hồi đủ bằng chứng (evidence_all = 1) nhưng LLM trả lời sai / ảo giác)
- **Câu hỏi**: How was the spatial aspect of the EEG signal computed?
- **Đáp án chuẩn**: `['we use a CNN BIBREF19 , in particular a four-layered 2D CNN stacking two convolutional and two fully connected hidden layers.', 'They use four-layered 2D CNN and two fully connected hidden layers on the channel covariance matrix to compute the spatial aspect.']` | **Dự đoán**: `The spatial aspect of the EEG signal was computed by calculating positive, semi-definite channel cross-covariance (CCV) matrices to capture electrode connectivity.` (F1=0.21)
- **Gold docs**: `['1904.04358#s4p0']` | **Context docs**: `['1904.04358#abs', '1904.04358#s8p0', '1904.04358#s9p3', '1904.04358#s8p1', '1904.04358#s3p0', '1904.04358#s5p1', '1904.04358#s5p0', '1904.04358#s4p0', '1904.04358#s9p0', '1904.04358#s9p1', '1904.04358#s1p0', '1904.04358#s10p0', '1904.04358#s6p0']`

### 12. `77c34f1033702278f7f044806c1eba0c6ecb8b04` — **constraint_or_hop_omission** (Bỏ sót điều kiện / thiếu bước suy luận (0 < evidence_recall < 1))
- **Câu hỏi**: Do they report results only on English data?
- **Đáp án chuẩn**: `['yes']` | **Dự đoán**: `unknown` (F1=0.00)
- **Gold docs**: `['1703.10344#fig0', '1703.10344#fig1', '1703.10344#s0p1', '1703.10344#s0p6', '1703.10344#s8p0', '1703.10344#s8p1', '1703.10344#s8p2']` | **Context docs**: `['1703.10344#s8p0', '1703.10344#s1p0', '1703.10344#s7p4', '1703.10344#s0p3', '1703.10344#s0p4', '1703.10344#s0p1', '1703.10344#s12p1', '1703.10344#s7p1', '1703.10344#abs', '1703.10344#s1p4', '1703.10344#s0p6', '1703.10344#s5p26', '1703.10344#s5p25', '1703.10344#s5p23', '1703.10344#s11p5', '1703.10344#s11p7', '1703.10344#s5p17', '1703.10344#s5p15', '1703.10344#s5p6', '1703.10344#s5p4', '1703.10344#s5p7', '1703.10344#s5p14', '1703.10344#s5p1', '1703.10344#s5p2', '1703.10344#s11p3', '1703.10344#s1p2', '1703.10344#s0p0', '1703.10344#s8p2', '1703.10344#s7p3', '1703.10344#s8p3', '1703.10344#s12p0', '1703.10344#s9p0', '1703.10344#s1p1', '1703.10344#s8p1', '1703.10344#s5p8', '1703.10344#s1p3', '1703.10344#s1p5', '1703.10344#s6p13', '1703.10344#s11p0', '1703.10344#s5p13', '1703.10344#s2p1', '1703.10344#s5p0', '1703.10344#s5p9', '1703.10344#s6p0', '1703.10344#s8p4', '1703.10344#s3p4', '1703.10344#s0p2', '1703.10344#s6p10', '1703.10344#s7p2', '1703.10344#s0p5', '1703.10344#s7p0', '1703.10344#s2p0', '1703.10344#s5p12', '1703.10344#s5p21', '1703.10344#s3p3', '1703.10344#s5p11', '1703.10344#s7p5', '1703.10344#s2p2', '1703.10344#s5p3', '1703.10344#s5p10', '1703.10344#s3p5', '1703.10344#s3p0', '1703.10344#s3p6']`

### 13. `dd76130ec5fac477123fe8880472d03fbafddef6` — **constraint_or_hop_omission** (Bỏ sót điều kiện / thiếu bước suy luận (0 < evidence_recall < 1))
- **Câu hỏi**: What is the state of the art described in the paper?
- **Đáp án chuẩn**: `['ELIZA,  PARRY, A.L.I.C.E., Cleverbot']` | **Dự đoán**: `The state of the art on conversational systems is discussed across three perspectives: types of interactions, types of architecture, and types of context reasoning.` (F1=0.00)
- **Gold docs**: `['1705.01214#s2p0', '1705.01214#s2p1', '1705.01214#s2p2', '1705.01214#s2p3', '1705.01214#s2p4']` | **Context docs**: `['1705.01214#s1p7', '1705.01214#s2p0', '1705.01214#s0p6', '1705.01214#s4p15', '1705.01214#s4p22', '1705.01214#s3p4', '1705.01214#s3p12', '1705.01214#s4p10', '1705.01214#s4p17', '1705.01214#s4p12', '1705.01214#s4p1', '1705.01214#s6p24', '1705.01214#s4p18', '1705.01214#s6p23', '1705.01214#s4p14', '1705.01214#s4p0', '1705.01214#s4p4', '1705.01214#s6p25', '1705.01214#s6p1', '1705.01214#s4p8', '1705.01214#s4p21', '1705.01214#s6p19', '1705.01214#s6p26', '1705.01214#s4p16', '1705.01214#s4p20', '1705.01214#s6p2', '1705.01214#s6p5', '1705.01214#s6p17', '1705.01214#s6p18', '1705.01214#s6p4', '1705.01214#s6p3', '1705.01214#fig18', '1705.01214#fig17', '1705.01214#fig8']`

### 14. `37edc25e39515ffc2d92115d2fcd9e6ceb18898b` — **constraint_or_hop_omission** (Bỏ sót điều kiện / thiếu bước suy luận (0 < evidence_recall < 1))
- **Câu hỏi**: What was the baseline?
- **Đáp án chuẩn**: `['SVMs, LR, BIBREF2', 'SVM INLINEFORM0, SVM INLINEFORM1, LR INLINEFORM2, MaxEnt']` | **Dự đoán**: `The baseline systems used Support Vector Machines (SVMs), Logistic Regressions (LRs), and unigram-based nbow+ representations.` (F1=0.12)
- **Gold docs**: `['1707.03569#fig3', '1707.03569#s2p10', '1707.03569#s2p6', '1707.03569#s2p8']` | **Context docs**: `['1707.03569#s2p12', '1707.03569#s2p10', '1707.03569#s2p3', '1707.03569#s2p5', '1707.03569#s2p7', '1707.03569#s2p6', '1707.03569#s1p2']`

### 15. `e431661f17347607c3d3d9764928385a8f3d9650` — **constraint_or_hop_omission** (Bỏ sót điều kiện / thiếu bước suy luận (0 < evidence_recall < 1))
- **Câu hỏi**: By how much did they improve?
- **Đáp án chuẩn**: `['They decrease MAE in 0.34']` | **Dự đoán**: `unknown` (F1=0.00)
- **Gold docs**: `['1707.03569#fig3', '1707.03569#s1p2', '1707.03569#s2p10', '1707.03569#s2p3', '1707.03569#s2p6']` | **Context docs**: `['1707.03569#s2p10', '1707.03569#s0p3', '1707.03569#s2p1', '1707.03569#s4p0', '1707.03569#s0p1', '1707.03569#s0p0', '1707.03569#s2p12', '1707.03569#s1p2', '1707.03569#s3p0', '1707.03569#s0p2', '1707.03569#abs', '1707.03569#s2p0', '1707.03569#s1p0']`

### 16. `cc608df2884e1e82679f663ed9d9d67a4b6c03f3` — **wrong_distractor** (Truy hồi nhầm tài liệu nhiễu (không có tài liệu vàng))
- **Câu hỏi**: What evaluation metrics did look at?
- **Đáp án chuẩn**: `['precision, recall, F1 and accuracy', 'Response time, resource consumption (memory, CPU, network bandwidth), precision, recall, F1, accuracy.']` | **Dự đoán**: `unknown` (F1=0.00)
- **Gold docs**: `['1705.01214#fig15', '1705.01214#s14p0']` | **Context docs**: `['1705.01214#s2p1', '1705.01214#s12p27', '1705.01214#s12p72', '1705.01214#s8p14', '1705.01214#s12p71', '1705.01214#s12p41', '1705.01214#s12p17', '1705.01214#s12p29', '1705.01214#s12p15', '1705.01214#s12p18', '1705.01214#s8p11', '1705.01214#s12p61', '1705.01214#s12p31', '1705.01214#s12p14', '1705.01214#s12p26', '1705.01214#s12p13', '1705.01214#s12p2', '1705.01214#s8p10', '1705.01214#s12p11', '1705.01214#s12p9', '1705.01214#s9p8', '1705.01214#s12p8', '1705.01214#s12p21', '1705.01214#s12p12', '1705.01214#s12p7', '1705.01214#s12p16', '1705.01214#s4p25', '1705.01214#s12p10', '1705.01214#s12p20', '1705.01214#s12p22', '1705.01214#s8p12', '1705.01214#s4p24', '1705.01214#s12p57', '1705.01214#s12p19', '1705.01214#s12p23', '1705.01214#s2p0', '1705.01214#s1p7', '1705.01214#s0p6', '1705.01214#s4p15', '1705.01214#s3p12', '1705.01214#s4p22', '1705.01214#s3p4']`

### 17. `3ddff6b707767c3dd54d7104fe88b628765cae58` — **wrong_distractor** (Truy hồi nhầm tài liệu nhiễu (không có tài liệu vàng))
- **Câu hỏi**: which datasets did they experiment with?
- **Đáp án chuẩn**: `['Universal Dependencies v1.2 treebanks for the following 16 languages: Bulgarian, Croatian, Czech, Danish, English, French, German,\nIndonesian, Italian, Norwegian, Persian, Polish, Portuguese, Slovenian, Spanish, and Swedish', 'Universal Dependencies v1.2 treebanks BIBREF21 , hereafter UD1.2']` | **Dự đoán**: `Datasets covering 16 languages (including UD1.2 corpora and the multilingual dataset from the SPMRL parsing shared task, such as the French TreeBank, Czech, French, Italian, and Indonesian).` (F1=0.29)
- **Gold docs**: `['1606.03676#s2p0', '1606.03676#s2p1']` | **Context docs**: `['1606.03676#abs', '1606.03676#s5p0', '1606.03676#s4p0', '1606.03676#s6p1', '1606.03676#s6p2', '1606.03676#s1p3', '1606.03676#s1p2', '1606.03676#s4p1', '1606.03676#s5p1', '1606.03676#s6p0', '1606.03676#fig3', '1606.03676#fig2', '1606.03676#s5p2']`

### 18. `6d4400f45bd97b812e946b8a682b018826e841f1` — **constraint_or_hop_omission** (Bỏ sót điều kiện / thiếu bước suy luận (0 < evidence_recall < 1))
- **Câu hỏi**: Which methods are considered to find examples of biases and unwarranted inferences??
- **Đáp án chuẩn**: `['spot patterns by just looking at a collection of images, tag all descriptions with part-of-speech information, I applied Louvain clustering', 'Looking for adjectives marking the noun "baby" and also looking for most-common adjectives related to certain nouns using POS-tagging']` | **Dự đoán**: `Manual methods such as a browser-based annotation tool, part-of-speech tagging for adjectives and nouns, and leveraging Flickr30K Entities with coreference annotations and Louvain clustering are considered to find examples of biases and unwarranted inferences.` (F1=0.20)
- **Gold docs**: `['1605.06083#s5p0', '1605.06083#s5p1', '1605.06083#s6p0']` | **Context docs**: `['1605.06083#s0p5', '1605.06083#s1p0', '1605.06083#s2p3', '1605.06083#s2p0', '1605.06083#s2p2', '1605.06083#s3p0', '1605.06083#s7p0', '1605.06083#s8p1', '1605.06083#s6p0', '1605.06083#s4p0']`

### 19. `46227b4265f1d300a5ed71bf40822829de662bc2` — **generation_or_hallucination** (Truy hồi đủ bằng chứng (evidence_all = 1) nhưng LLM trả lời sai / ảo giác)
- **Câu hỏi**: What dataset is used in this paper?
- **Đáp án chuẩn**: `['AMR Bank, CNN-Dailymail', 'AMR Bank BIBREF10, CNN-Dailymail ( BIBREF11 BIBREF12 )']` | **Dự đoán**: `The paper uses two datasets: the proxy report section of the AMR Bank and the non-anonymized CNN-Dailymail corpus.` (F1=0.35)
- **Gold docs**: `['1706.01678#s2p0']` | **Context docs**: `['1706.01678#s2p0', '1706.01678#s0p7', '1706.01678#s2p1', '1706.01678#s7p1', '1706.01678#s13p0', '1706.01678#s9p0', '1706.01678#s7p4', '1706.01678#s4p0', '1706.01678#s7p3', '1706.01678#s15p1', '1706.01678#s15p2', '1706.01678#s0p6', '1706.01678#s5p4', '1706.01678#s0p2', '1706.01678#s0p0', '1706.01678#s0p1']`

### 20. `a1dac888f63c9efaf159d9bdfde7c938636f07b1` — **constraint_or_hop_omission** (Bỏ sót điều kiện / thiếu bước suy luận (0 < evidence_recall < 1))
- **Câu hỏi**: what dataset is used in this paper?
- **Đáp án chuẩn**: `[' the same datasets as BIBREF7', 'same datasets as BIBREF7']` | **Dự đoán**: `The datasets used in the paper include the Flickr photo tags, the Natura 2000 dataset, and the ScenicOrNot crowdsourced dataset.` (F1=0.11)
- **Gold docs**: `['1810.12091#s6p0', '1810.12091#s7p1', '1810.12091#s7p6']` | **Context docs**: `['1810.12091#s10p1', '1810.12091#s0p2', '1810.12091#s0p3', '1810.12091#s10p2', '1810.12091#fig2', '1810.12091#s7p6', '1810.12091#s7p1', '1810.12091#s5p4', '1810.12091#s0p4', '1810.12091#s2p3', '1810.12091#fig1', '1810.12091#s7p0', '1810.12091#fig0', '1810.12091#s3p0', '1810.12091#s11p0', '1810.12091#s12p0', '1810.12091#abs', '1810.12091#s7p4']`
