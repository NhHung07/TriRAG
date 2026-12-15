# Phân tích lỗi — `repro_raptor_qasper`

## Phân bố các loại lỗi theo phương pháp

| method | n_total | n_wrong | missing_evidence | constraint_or_hop_omission | wrong_distractor | generation_or_hallucination |
|---|---|---|---|---|---|---|
| bm25 | 50 | 43 | 0 (0.0%) | 6 (14.0%) | 29 (67.4%) | 8 (18.6%) |
| dense | 50 | 37 | 0 (0.0%) | 11 (29.7%) | 16 (43.2%) | 10 (27.0%) |
| hybrid | 50 | 37 | 0 (0.0%) | 12 (32.4%) | 15 (40.5%) | 10 (27.0%) |
| raptor | 50 | 38 | 0 (0.0%) | 13 (34.2%) | 13 (34.2%) | 12 (31.6%) |
| raptor_hybrid | 50 | 40 | 0 (0.0%) | 9 (22.5%) | 18 (45.0%) | 13 (32.5%) |
| raptor_traversal | 50 | 39 | 0 (0.0%) | 11 (28.2%) | 13 (33.3%) | 15 (38.5%) |

## Phương pháp: `bm25` (43/50 câu F1 < 0.5)

### 1. `d9b6c61fc6d29ad399d27b931b6cb7b1117b314a` — **wrong_distractor** (Truy hồi nhầm tài liệu nhiễu (không có tài liệu vàng))
- **Câu hỏi**: Where is a question generation model used?
- **Đáp án chuẩn**: `['The question generation model provides each candidate answer with a score by measuring semantic relevance between the question and the generated question based on the semantics of the candidate answer. ', 'framework consisting of both a question answering model and a question generation model']` | **Dự đoán**: `unknown` (F1=0.00)
- **Gold docs**: `['1809.04267#s0p3']` | **Context docs**: `['1809.04267#s5p6', '1809.04267#s6p2', '1809.04267#s8p7', '1809.04267#s8p2', '1809.04267#s8p1']`

### 2. `9c33b340aefbc1f15b6eb6fb3e23ee615ce5b570` — **wrong_distractor** (Truy hồi nhầm tài liệu nhiễu (không có tài liệu vàng))
- **Câu hỏi**: How was the spatial aspect of the EEG signal computed?
- **Đáp án chuẩn**: `['we use a CNN BIBREF19 , in particular a four-layered 2D CNN stacking two convolutional and two fully connected hidden layers.', 'They use four-layered 2D CNN and two fully connected hidden layers on the channel covariance matrix to compute the spatial aspect.']` | **Dự đoán**: `The spatial aspect was computed by concatenating the last fully-connected layer from a CNN with its counterpart in an LSTM to form a joint spatio-temporal encoding of the cross-covariance matrix.` (F1=0.23)
- **Gold docs**: `['1904.04358#s4p0']` | **Context docs**: `['1904.04358#s0p1', '1904.04358#s11p0', '1904.04358#s9p3', '1904.04358#s5p0', '1904.04358#s8p0']`

### 3. `326588b1de9ba0fd049ab37c907e6e5413e14acd` — **constraint_or_hop_omission** (Bỏ sót điều kiện / thiếu bước suy luận (0 < evidence_recall < 1))
- **Câu hỏi**: what state of the art methods did they compare with?
- **Đáp án chuẩn**: `['OpenNMT, PBMT-R, Hybrid, SBMT-SARI, Dress']` | **Dự đoán**: `The provided context does not specify the names of the state-of-the-art methods used for comparison.` (F1=0.00)
- **Gold docs**: `['1810.04428#s5p4', '1810.04428#s5p5']` | **Context docs**: `['1810.04428#abs', '1810.04428#s5p3', '1810.04428#s1p2', '1810.04428#s3p3', '1810.04428#s5p4']`

### 4. `dd76130ec5fac477123fe8880472d03fbafddef6` — **wrong_distractor** (Truy hồi nhầm tài liệu nhiễu (không có tài liệu vàng))
- **Câu hỏi**: What is the state of the art described in the paper?
- **Đáp án chuẩn**: `['ELIZA,  PARRY, A.L.I.C.E., Cleverbot']` | **Dự đoán**: `The state of the art consists of approaches for context reasoning that primarily rely on rules using logics and knowledge bases, such as FOL statements, to process dialogue history.` (F1=0.00)
- **Gold docs**: `['1705.01214#s2p0', '1705.01214#s2p1', '1705.01214#s2p2', '1705.01214#s2p3', '1705.01214#s2p4']` | **Context docs**: `['1705.01214#s3p20', '1705.01214#s1p7', '1705.01214#s0p5', '1705.01214#s6p7', '1705.01214#s12p3']`

### 5. `e8f969ffd637b82d04d3be28c51f0f3ca6b3883e` — **generation_or_hallucination** (Truy hồi đủ bằng chứng (evidence_all = 1) nhưng LLM trả lời sai / ảo giác)
- **Câu hỏi**: Which evaluation methods are used?
- **Đáp án chuẩn**: `['Quantitative evaluation methods using ROUGE, Recall, Precision and F1.', 'standard ROGUE metric, Recall, Precision and INLINEFORM0 scores for ROGUE-1,  INLINEFORM2 scores for ROGUE-2 and ROGUE-L']` | **Dự đoán**: `The evaluation methods used are the ROGUE metric and human evaluation.` (F1=0.33)
- **Gold docs**: `['1706.01678#s8p0']` | **Context docs**: `['1706.01678#s11p1', '1706.01678#s0p7', '1706.01678#s8p0', '1706.01678#abs', '1706.01678#s14p1']`

### 6. `b65a83a24fc66728451bb063cf6ec50134c8bfb0` — **wrong_distractor** (Truy hồi nhầm tài liệu nhiễu (không có tài liệu vàng))
- **Câu hỏi**: How are sentences selected from the summary graph?
- **Đáp án chuẩn**: `[' finding the important sentences from the story, extracting the key information from those sentences using their AMR graphs', ' Two methods: first is to simply pick initial few sentences,  second is to capture the relation between the two most important entities  (select the first sentence which contains both these entities).']` | **Dự đoán**: `unknown` (F1=0.00)
- **Gold docs**: `['1706.01678#s5p0', '1706.01678#s5p6']` | **Context docs**: `['1706.01678#s15p1', '1706.01678#s0p5', '1706.01678#s14p0', '1706.01678#s8p3', '1706.01678#s16p0']`

### 7. `f9f59c171531c452bd2767dc332dc74cadee5120` — **wrong_distractor** (Truy hồi nhầm tài liệu nhiễu (không có tài liệu vàng))
- **Câu hỏi**: How many subjects does the EEG data come from?
- **Đáp án chuẩn**: `['14', '14 participants']` | **Dự đoán**: `The EEG data comes from 14 individuals.` (F1=0.29)
- **Gold docs**: `['1904.04358#s7p0']` | **Context docs**: `['1904.04358#fig0', '1904.04358#s9p0', '1904.04358#s0p1', '1904.04358#s0p2', '1904.04358#s8p0']`

### 8. `7ae38f51243cb80b16a1df14872b72a1f8a2048f` — **wrong_distractor** (Truy hồi nhầm tài liệu nhiễu (không có tài liệu vàng))
- **Câu hỏi**: How do they demonstrate that this type of EEG has discriminative information about the intended articulatory movements responsible for speech?
- **Đáp án chuẩn**: `['we plot T-distributed Stochastic Neighbor Embedding (tSNE) corresponding to INLINEFORM0 and V/C classification tasks in Fig. FIGREF8 .']` | **Dự đoán**: `They demonstrate this visually, showing that the speech imagery EEG possesses significant discriminative information about the intended articulatory movements responsible for natural speech synthesis.` (F1=0.00)
- **Gold docs**: `['1904.04358#fig2', '1904.04358#s9p2']` | **Context docs**: `['1904.04358#abs', '1904.04358#s0p2', '1904.04358#s0p0', '1904.04358#s0p1', '1904.04358#s1p0']`

### 9. `ce2b921e4442a21555d65d8ce4ef7e3bde931dfc` — **wrong_distractor** (Truy hồi nhầm tài liệu nhiễu (không có tài liệu vàng))
- **Câu hỏi**: What languages are the model transferred to?
- **Đáp án chuẩn**: `['French (fr), Russian (ru), Arabic (ar), Chinese (zh), Hindi (hi), and Vietnamese (vi)']` | **Dự đoán**: `The provided context does not specify the names of the six languages, only that the models were evaluated on six languages.` (F1=0.00)
- **Gold docs**: `['2002.07306#s8p0']` | **Context docs**: `['2002.07306#s6p0', '2002.07306#s0p2', '2002.07306#s0p1', '2002.07306#abs', '2002.07306#s14p0']`

### 10. `a9a532399237b514c1227f2d6be8601474e669be` — **generation_or_hallucination** (Truy hồi đủ bằng chứng (evidence_all = 1) nhưng LLM trả lời sai / ảo giác)
- **Câu hỏi**: What existing dataset is re-examined and corrected for training?
- **Đáp án chuẩn**: `[' UM Inventory ']` | **Dự đoán**: `The UM Inventory, a public dataset created by researchers from the University of Minnesota.` (F1=0.31)
- **Gold docs**: `['1910.14076#s1p1']` | **Context docs**: `['1910.14076#s0p2', '1910.14076#abs', '1910.14076#s7p0', '1910.14076#s1p1', '1910.14076#s7p1']`

### 11. `fb1227b3681c69f60eb0539e16c5a8cd784177a7` — **wrong_distractor** (Truy hồi nhầm tài liệu nhiễu (không có tài liệu vàng))
- **Câu hỏi**: What features are used to represent the salience and relative authority of entities?
- **Đáp án chuẩn**: `['Salience features positional features, occurrence frequency and the internal POS structure of the entity and the sentence it occurs in.\nThe relative authority of entity features:   comparative relevance of the news article to the different entities occurring in it.', 'positional features, occurrence frequency, internal POS structure of the entity and the sentence it occurs in, relative entity frequency, centrality measures like PageRank ']` | **Dự đoán**: `Salience is represented by features including entity frequency in a document, positioning, grammatical function, and internal entity structure. Relative authority is measured by the popularity or noteworthy status of an entity in the real world.` (F1=0.41)
- **Gold docs**: `['1703.10344#s5p5', '1703.10344#s5p6', '1703.10344#s5p9']` | **Context docs**: `['1703.10344#s1p5', '1703.10344#s5p29', '1703.10344#s4p1', '1703.10344#s1p2', '1703.10344#s0p4']`

### 12. `a712718e6596ba946f29a99838d82f95b9ebb1ce` — **wrong_distractor** (Truy hồi nhầm tài liệu nhiễu (không có tài liệu vàng))
- **Câu hỏi**: How big are improvements of small-scale unbalanced datasets when sentence representation is enhanced with topic information?
- **Đáp án chuẩn**: `['7.36% on accuracy and 9.69% on F1 score', 'it has 0.024 improvement in accuracy comparing to ELMO Only and  0.006 improvement in F1 score  comparing to ELMO Only too']` | **Dự đoán**: `Enhancing the sentence representation with topic information improves performance on small-scale unbalanced training datasets by a large margin.` (F1=0.08)
- **Gold docs**: `['1910.14076#fig1', '1910.14076#s4p2']` | **Context docs**: `['1910.14076#abs', '1910.14076#s4p3', '1910.14076#s3p3', '1910.14076#s7p0', '1910.14076#s3p2']`

### 13. `4625cfba3083346a96e573af5464bc26c34ec943` — **wrong_distractor** (Truy hồi nhầm tài liệu nhiễu (không có tài liệu vàng))
- **Câu hỏi**: by how much did their model improve?
- **Đáp án chuẩn**: `['For the WikiLarge dataset, the improvement over baseline NMT is 2.11 BLEU, 1.7 FKGL and 1.07 SARI.\nFor the WikiSmall dataset, the improvement over baseline NMT is  8.37 BLEU.', '6.37 BLEU']` | **Dự đoán**: `unknown` (F1=0.00)
- **Gold docs**: `['1810.04428#s5p6', '1810.04428#s5p7']` | **Context docs**: `['1810.04428#s5p3', '1810.04428#s1p0', '1810.04428#s4p0', '1810.04428#s0p2', '1810.04428#s3p4']`

### 14. `f9aa055bf73185ba939dfb03454384810eb17ad1` — **wrong_distractor** (Truy hồi nhầm tài liệu nhiễu (không có tài liệu vàng))
- **Câu hỏi**: How much training data from the non-English language is used by the system?
- **Đáp án chuẩn**: `['No data. Pretrained model is used.']` | **Dự đoán**: `unknown` (F1=0.00)
- **Gold docs**: `['2002.07306#s0p2']` | **Context docs**: `['2002.07306#s0p1', '2002.07306#s17p0', '2002.07306#s13p0', '2002.07306#s17p2', '2002.07306#fig2']`

### 15. `d01c51155e4719bf587d114bcd403b273c77246f` — **wrong_distractor** (Truy hồi nhầm tài liệu nhiễu (không có tài liệu vàng))
- **Câu hỏi**: What datasets are used for evaluation?
- **Đáp án chuẩn**: `['United Nations Parallel Corpus, IIT Bombay corpus, OpenSubtitles 2018']` | **Dự đoán**: `UD datasets are used for supervised dependency parsing evaluation, and XNLI is used for zero-shot classification.` (F1=0.00)
- **Gold docs**: `['2002.07306#s8p1']` | **Context docs**: `['2002.07306#fig6', '2002.07306#fig2', '2002.07306#s16p0', '2002.07306#fig4', '2002.07306#fig1']`

### 16. `57f23dfc264feb62f45d9a9e24c60bd73d7fe563` — **wrong_distractor** (Truy hồi nhầm tài liệu nhiễu (không có tài liệu vàng))
- **Câu hỏi**: what is the size of the augmented dataset?
- **Đáp án chuẩn**: `['609']` | **Dự đoán**: `unknown` (F1=0.00)
- **Gold docs**: `['1811.12254#fig0', '1811.12254#fig3', '1811.12254#s1p1', '1811.12254#s3p1', '1811.12254#s7p2']` | **Context docs**: `['1811.12254#s9p0', '1811.12254#fig2', '1811.12254#s6p1', '1811.12254#s6p4', '1811.12254#s9p1']`

### 17. `3e432d71512ffbd790a482c716e7079ee78ce732` — **wrong_distractor** (Truy hồi nhầm tài liệu nhiễu (không có tài liệu vàng))
- **Câu hỏi**: What datasets are used?
- **Đáp án chuẩn**: `['Custom dataset with user questions; set of documents, twitter posts and news articles, all related to finance.', 'a self-collected financial intents dataset in Portuguese']` | **Dự đoán**: `unknown` (F1=0.00)
- **Gold docs**: `['1705.01214#s12p62', '1705.01214#s12p64']` | **Context docs**: `['1705.01214#s14p5', '1705.01214#s12p2', '1705.01214#s9p38', '1705.01214#s3p18', '1705.01214#s1p3']`

### 18. `a9337636b52de375c852682a2561af2c1db5ec63` — **wrong_distractor** (Truy hồi nhầm tài liệu nhiễu (không có tài liệu vàng))
- **Câu hỏi**: Do they employ their indexing-based method to create a sample of a QA Wikipedia dataset?
- **Đáp án chuẩn**: `['yes', 'no']` | **Dự đoán**: `Yes, they present an indexing-based method for the creation of a silver-standard dataset for answer retrieval using the entire Wikipedia.` (F1=0.00)
- **Gold docs**: `['1801.02073#s3p2']` | **Context docs**: `['1801.02073#s3p0', '1801.02073#abs', '1801.02073#s0p2', '1801.02073#s6p0', '1801.02073#s7p0']`

### 19. `2ee715c7c6289669f11a79743a6b2b696073805d` — **wrong_distractor** (Truy hồi nhầm tài liệu nhiễu (không có tài liệu vàng))
- **Câu hỏi**: What baseline model is used?
- **Đáp án chuẩn**: `['For Article-Entity placement, they consider two baselines: the first one using only salience-based features, and the second baseline checks if the entity appears in the title of the article. \n\nFor Article-Section Placement, they consider two baselines: the first picks the section with the highest lexical similarity to the article, and the second one picks the most frequent section.', 'B1. The first baseline uses only the salience-based features by Dunietz and Gillick BIBREF11 ., B2. The second baseline assigns the value relevant to a pair INLINEFORM0 , if and only if INLINEFORM1 appears in the title of INLINEFORM2 .\n\n, S1: Pick the section from template INLINEFORM0 with the highest lexical similarity to INLINEFORM1 : S1 INLINEFORM2, S2: Place the news into the most frequent section in INLINEFORM0']` | **Dự đoán**: `The baseline models mentioned are S1, S2, and B1.` (F1=0.16)
- **Gold docs**: `['1703.10344#s11p0', '1703.10344#s11p1', '1703.10344#s11p2', '1703.10344#s11p3', '1703.10344#s5p18', '1703.10344#s5p19', '1703.10344#s5p20', '1703.10344#s5p21']` | **Context docs**: `['1703.10344#s7p1', '1703.10344#s11p6', '1703.10344#fig8', '1703.10344#s5p8', '1703.10344#s11p10']`

### 20. `3ddff6b707767c3dd54d7104fe88b628765cae58` — **wrong_distractor** (Truy hồi nhầm tài liệu nhiễu (không có tài liệu vàng))
- **Câu hỏi**: which datasets did they experiment with?
- **Đáp án chuẩn**: `['Universal Dependencies v1.2 treebanks for the following 16 languages: Bulgarian, Croatian, Czech, Danish, English, French, German,\nIndonesian, Italian, Norwegian, Persian, Polish, Portuguese, Slovenian, Spanish, and Swedish', 'Universal Dependencies v1.2 treebanks BIBREF21 , hereafter UD1.2']` | **Dự đoán**: `They experimented with datasets covering 16 languages.` (F1=0.12)
- **Gold docs**: `['1606.03676#s2p0', '1606.03676#s2p1']` | **Context docs**: `['1606.03676#s0p4', '1606.03676#abs', '1606.03676#s4p0', '1606.03676#s3p0', '1606.03676#s5p0']`

## Phương pháp: `dense` (37/50 câu F1 < 0.5)

### 1. `e8f969ffd637b82d04d3be28c51f0f3ca6b3883e` — **generation_or_hallucination** (Truy hồi đủ bằng chứng (evidence_all = 1) nhưng LLM trả lời sai / ảo giác)
- **Câu hỏi**: Which evaluation methods are used?
- **Đáp án chuẩn**: `['Quantitative evaluation methods using ROUGE, Recall, Precision and F1.', 'standard ROGUE metric, Recall, Precision and INLINEFORM0 scores for ROGUE-1,  INLINEFORM2 scores for ROGUE-2 and ROGUE-L']` | **Dự đoán**: `The evaluation methods used are the ROGUE metric (specifically ROGUE-1, ROGUE-2, and ROGUE-L) and human evaluation.` (F1=0.47)
- **Gold docs**: `['1706.01678#s8p0']` | **Context docs**: `['1706.01678#s8p0', '1706.01678#s0p1', '1706.01678#s11p1', '1706.01678#s8p4', '1706.01678#s11p0']`

### 2. `d9b6c61fc6d29ad399d27b931b6cb7b1117b314a` — **wrong_distractor** (Truy hồi nhầm tài liệu nhiễu (không có tài liệu vàng))
- **Câu hỏi**: Where is a question generation model used?
- **Đáp án chuẩn**: `['The question generation model provides each candidate answer with a score by measuring semantic relevance between the question and the generated question based on the semantics of the candidate answer. ', 'framework consisting of both a question answering model and a question generation model']` | **Dự đoán**: `The question generation model is used in knowledge based machine reading comprehension to generate a question based on the semantics of a candidate answer.` (F1=0.45)
- **Gold docs**: `['1809.04267#s0p3']` | **Context docs**: `['1809.04267#s7p0', '1809.04267#s8p0', '1809.04267#fig4', '1809.04267#s2p2', '1809.04267#s8p1']`

### 3. `f9aa055bf73185ba939dfb03454384810eb17ad1` — **wrong_distractor** (Truy hồi nhầm tài liệu nhiễu (không có tài liệu vàng))
- **Câu hỏi**: How much training data from the non-English language is used by the system?
- **Đáp án chuẩn**: `['No data. Pretrained model is used.']` | **Dự đoán**: `unknown` (F1=0.00)
- **Gold docs**: `['2002.07306#s0p2']` | **Context docs**: `['2002.07306#s0p1', '2002.07306#abs', '2002.07306#s17p1', '2002.07306#s17p0', '2002.07306#s0p0']`

### 4. `dd76130ec5fac477123fe8880472d03fbafddef6` — **constraint_or_hop_omission** (Bỏ sót điều kiện / thiếu bước suy luận (0 < evidence_recall < 1))
- **Câu hỏi**: What is the state of the art described in the paper?
- **Đáp án chuẩn**: `['ELIZA,  PARRY, A.L.I.C.E., Cleverbot']` | **Dự đoán**: `The state of the art is discussed in terms of three perspectives: types of interactions, types of architecture, and types of context reasoning.` (F1=0.00)
- **Gold docs**: `['1705.01214#s2p0', '1705.01214#s2p1', '1705.01214#s2p2', '1705.01214#s2p3', '1705.01214#s2p4']` | **Context docs**: `['1705.01214#s1p7', '1705.01214#s2p0', '1705.01214#s9p38', '1705.01214#s3p0', '1705.01214#s8p6']`

### 5. `ce2b921e4442a21555d65d8ce4ef7e3bde931dfc` — **wrong_distractor** (Truy hồi nhầm tài liệu nhiễu (không có tài liệu vàng))
- **Câu hỏi**: What languages are the model transferred to?
- **Đáp án chuẩn**: `['French (fr), Russian (ru), Arabic (ar), Chinese (zh), Hindi (hi), and Vietnamese (vi)']` | **Dự đoán**: `The provided context does not specify the names of the six languages, only that the models were evaluated on six languages.` (F1=0.00)
- **Gold docs**: `['2002.07306#s8p0']` | **Context docs**: `['2002.07306#s0p1', '2002.07306#abs', '2002.07306#s0p2', '2002.07306#s0p0', '2002.07306#s0p4']`

### 6. `30e21f5bc1d2f80f422c56d62abca9cd3f2cd4a1` — **wrong_distractor** (Truy hồi nhầm tài liệu nhiễu (không có tài liệu vàng))
- **Câu hỏi**: How do they analyze contextual similaries across datasets?
- **Đáp án chuẩn**: `['They compare the tasks that the datasets are suitable for, average number of answer candidates per question, number of token types, average answer candidate lengths, average question lengths, question-answer word overlap.']` | **Dự đoán**: `They perform an intrinsic analysis regarding contextual similarities, question types, and answer categories.` (F1=0.20)
- **Gold docs**: `['1801.02073#s2p0', '1801.02073#s2p1']` | **Context docs**: `['1801.02073#s7p0', '1801.02073#s6p0', '1801.02073#s0p2', '1801.02073#s1p2', '1801.02073#s3p0']`

### 7. `2ee715c7c6289669f11a79743a6b2b696073805d` — **constraint_or_hop_omission** (Bỏ sót điều kiện / thiếu bước suy luận (0 < evidence_recall < 1))
- **Câu hỏi**: What baseline model is used?
- **Đáp án chuẩn**: `['For Article-Entity placement, they consider two baselines: the first one using only salience-based features, and the second baseline checks if the entity appears in the title of the article. \n\nFor Article-Section Placement, they consider two baselines: the first picks the section with the highest lexical similarity to the article, and the second one picks the most frequent section.', 'B1. The first baseline uses only the salience-based features by Dunietz and Gillick BIBREF11 ., B2. The second baseline assigns the value relevant to a pair INLINEFORM0 , if and only if INLINEFORM1 appears in the title of INLINEFORM2 .\n\n, S1: Pick the section from template INLINEFORM0 with the highest lexical similarity to INLINEFORM1 : S1 INLINEFORM2, S2: Place the news into the most frequent section in INLINEFORM0']` | **Dự đoán**: `The baseline models used are B1, which utilizes salience-based features, and B2, which assigns relevance based on the appearance of an entity in an article title. Additionally, S1 and S2 are mentioned as baseline approaches for the ASP task.` (F1=0.32)
- **Gold docs**: `['1703.10344#s11p0', '1703.10344#s11p1', '1703.10344#s11p2', '1703.10344#s11p3', '1703.10344#s5p18', '1703.10344#s5p19', '1703.10344#s5p20', '1703.10344#s5p21']` | **Context docs**: `['1703.10344#s5p26', '1703.10344#s11p10', '1703.10344#s5p25', '1703.10344#s5p20', '1703.10344#s5p21']`

### 8. `37f8c034a14c7b4d0ab2e0ed1b827cc0eaa71ac6` — **wrong_distractor** (Truy hồi nhầm tài liệu nhiễu (không có tài liệu vàng))
- **Câu hỏi**: What metrics are used for evaluation?
- **Đáp án chuẩn**: `['translation probabilities, Labeled Attachment Scores (LAS)', 'accuracy, Labeled Attachment Scores (LAS)']` | **Dự đoán**: `The metrics used for evaluation are average accuracy for classification tasks and LAS score for dependency parsing.` (F1=0.19)
- **Gold docs**: `['2002.07306#s10p0', '2002.07306#s13p0', '2002.07306#s14p0']` | **Context docs**: `['2002.07306#s17p1', '2002.07306#s11p1', '2002.07306#s2p2', '2002.07306#fig2', '2002.07306#s11p0']`

### 9. `a712718e6596ba946f29a99838d82f95b9ebb1ce` — **constraint_or_hop_omission** (Bỏ sót điều kiện / thiếu bước suy luận (0 < evidence_recall < 1))
- **Câu hỏi**: How big are improvements of small-scale unbalanced datasets when sentence representation is enhanced with topic information?
- **Đáp án chuẩn**: `['7.36% on accuracy and 9.69% on F1 score', 'it has 0.024 improvement in accuracy comparing to ELMO Only and  0.006 improvement in F1 score  comparing to ELMO Only too']` | **Dự đoán**: `Enhancing the sentence representation with topic information improves the performance on small-scale unbalanced training datasets by a large margin.` (F1=0.08)
- **Gold docs**: `['1910.14076#fig1', '1910.14076#s4p2']` | **Context docs**: `['1910.14076#abs', '1910.14076#s7p0', '1910.14076#s4p3', '1910.14076#s8p0', '1910.14076#s4p2']`

### 10. `cc850bc8245a7ae790e1f59014371d4f35cd46d7` — **wrong_distractor** (Truy hồi nhầm tài liệu nhiễu (không có tài liệu vàng))
- **Câu hỏi**: How do they determine the exact section to use the input article?
- **Đáp án chuẩn**: `['They use a multi-class classifier to determine the section it should be cited']` | **Dự đoán**: `They determine the correct section by using section templates constructed for specific entity classes and measuring the overall fit of the news article to those sections.` (F1=0.24)
- **Gold docs**: `['1703.10344#s6p0', '1703.10344#s8p4']` | **Context docs**: `['1703.10344#s6p7', '1703.10344#s6p3', '1703.10344#s3p5', '1703.10344#s11p5', '1703.10344#s12p0']`

### 11. `d571e0b0f402a3d36fb30d70cdcd2911df883bc7` — **wrong_distractor** (Truy hồi nhầm tài liệu nhiễu (không có tài liệu vàng))
- **Câu hỏi**: Is the system tested on low-resource languages?
- **Đáp án chuẩn**: `['yes']` | **Dự đoán**: `Yes, the approach enables zero-shot transfer of NLP tasks from high-resource languages to low-resource ones.` (F1=0.00)
- **Gold docs**: `['2002.07306#s8p0']` | **Context docs**: `['2002.07306#s0p0', '2002.07306#abs', '2002.07306#s11p0', '2002.07306#s11p2', '2002.07306#s19p0']`

### 12. `9c33b340aefbc1f15b6eb6fb3e23ee615ce5b570` — **wrong_distractor** (Truy hồi nhầm tài liệu nhiễu (không có tài liệu vàng))
- **Câu hỏi**: How was the spatial aspect of the EEG signal computed?
- **Đáp án chuẩn**: `['we use a CNN BIBREF19 , in particular a four-layered 2D CNN stacking two convolutional and two fully connected hidden layers.', 'They use four-layered 2D CNN and two fully connected hidden layers on the channel covariance matrix to compute the spatial aspect.']` | **Dự đoán**: `The spatial aspect was computed by calculating the channel cross-covariance between electrodes, resulting in positive, semi-definite matrices that encode the connectivity of the electrodes.` (F1=0.15)
- **Gold docs**: `['1904.04358#s4p0']` | **Context docs**: `['1904.04358#s3p0', '1904.04358#abs', '1904.04358#s5p1', '1904.04358#s8p0', '1904.04358#s5p0']`

### 13. `77c34f1033702278f7f044806c1eba0c6ecb8b04` — **wrong_distractor** (Truy hồi nhầm tài liệu nhiễu (không có tài liệu vàng))
- **Câu hỏi**: Do they report results only on English data?
- **Đáp án chuẩn**: `['yes']` | **Dự đoán**: `unknown` (F1=0.00)
- **Gold docs**: `['1703.10344#fig0', '1703.10344#fig1', '1703.10344#s0p1', '1703.10344#s0p6', '1703.10344#s8p0', '1703.10344#s8p1', '1703.10344#s8p2']` | **Context docs**: `['1703.10344#s5p28', '1703.10344#s5p27', '1703.10344#s5p25', '1703.10344#s1p2', '1703.10344#s0p0']`

### 14. `3e432d71512ffbd790a482c716e7079ee78ce732` — **wrong_distractor** (Truy hồi nhầm tài liệu nhiễu (không có tài liệu vàng))
- **Câu hỏi**: What datasets are used?
- **Đáp án chuẩn**: `['Custom dataset with user questions; set of documents, twitter posts and news articles, all related to finance.', 'a self-collected financial intents dataset in Portuguese']` | **Dự đoán**: `The provided context mentions the Switchboard dataset and the set of tasks for the Dialog State Tracking Challenge (DSTC).` (F1=0.25)
- **Gold docs**: `['1705.01214#s12p62', '1705.01214#s12p64']` | **Context docs**: `['1705.01214#s4p11', '1705.01214#s9p25', '1705.01214#s9p29', '1705.01214#s5p1', '1705.01214#s4p10']`

### 15. `a6a48de63c1928238b37c2a01c924b852fe752f8` — **constraint_or_hop_omission** (Bỏ sót điều kiện / thiếu bước suy luận (0 < evidence_recall < 1))
- **Câu hỏi**: Which other methods do they compare with?
- **Đáp án chuẩn**: `['Lead-3, Lead-1-AMR', 'Lead-3 model,  Lead-1-AMR, BIBREF0 ']` | **Dự đoán**: `They compare their summary graph extraction step with the previous work (BIBREF0) and compare their generated summaries with the Lead-1 and Lead-1-AMR models.` (F1=0.16)
- **Gold docs**: `['1706.01678#s7p1', '1706.01678#s7p4', '1706.01678#s8p3']` | **Context docs**: `['1706.01678#s8p0', '1706.01678#s11p2', '1706.01678#s8p3', '1706.01678#s0p1', '1706.01678#s8p4']`

### 16. `a1dac888f63c9efaf159d9bdfde7c938636f07b1` — **generation_or_hallucination** (Truy hồi đủ bằng chứng (evidence_all = 1) nhưng LLM trả lời sai / ảo giác)
- **Câu hỏi**: what dataset is used in this paper?
- **Đáp án chuẩn**: `[' the same datasets as BIBREF7', 'same datasets as BIBREF7']` | **Dự đoán**: `The paper uses the ScenicOrNot dataset for landscape beauty predictions, the Natura 2000 dataset for species distribution, and structured environmental data including CORINE land cover classes and SoilGrids.` (F1=0.00)
- **Gold docs**: `['1810.12091#s6p0', '1810.12091#s7p1', '1810.12091#s7p6']` | **Context docs**: `['1810.12091#s7p6', '1810.12091#s7p1', '1810.12091#s6p0', '1810.12091#s7p5', '1810.12091#s8p0']`

### 17. `7ae38f51243cb80b16a1df14872b72a1f8a2048f` — **wrong_distractor** (Truy hồi nhầm tài liệu nhiễu (không có tài liệu vàng))
- **Câu hỏi**: How do they demonstrate that this type of EEG has discriminative information about the intended articulatory movements responsible for speech?
- **Đáp án chuẩn**: `['we plot T-distributed Stochastic Neighbor Embedding (tSNE) corresponding to INLINEFORM0 and V/C classification tasks in Fig. FIGREF8 .']` | **Dự đoán**: `They demonstrate this visually, showing that speech imagery EEG contains significant discriminative information about the intended articulatory movements responsible for natural speech synthesis.` (F1=0.00)
- **Gold docs**: `['1904.04358#fig2', '1904.04358#s9p2']` | **Context docs**: `['1904.04358#s0p2', '1904.04358#s1p0', '1904.04358#s0p1', '1904.04358#abs', '1904.04358#s10p0']`

### 18. `c7b6e6cb997de1660fd24d31759fe6bb21c7863f` — **generation_or_hallucination** (Truy hồi đủ bằng chứng (evidence_all = 1) nhưng LLM trả lời sai / ảo giác)
- **Câu hỏi**: How many electrodes were used on the subject in EEG sessions?
- **Đáp án chuẩn**: `['1913 signals']` | **Dự đoán**: `unknown` (F1=0.00)
- **Gold docs**: `['1904.04358#s8p0']` | **Context docs**: `['1904.04358#s3p0', '1904.04358#s7p0', '1904.04358#s8p0', '1904.04358#s0p1', '1904.04358#abs']`

### 19. `d01c51155e4719bf587d114bcd403b273c77246f` — **wrong_distractor** (Truy hồi nhầm tài liệu nhiễu (không có tài liệu vàng))
- **Câu hỏi**: What datasets are used for evaluation?
- **Đáp án chuẩn**: `['United Nations Parallel Corpus, IIT Bombay corpus, OpenSubtitles 2018']` | **Dự đoán**: `The XNLI dataset and Universal Dependencies v2.4 are used for evaluation.` (F1=0.00)
- **Gold docs**: `['2002.07306#s8p1']` | **Context docs**: `['2002.07306#s8p3', '2002.07306#fig1', '2002.07306#s16p1', '2002.07306#s11p1', '2002.07306#s7p0']`

### 20. `a9a532399237b514c1227f2d6be8601474e669be` — **generation_or_hallucination** (Truy hồi đủ bằng chứng (evidence_all = 1) nhưng LLM trả lời sai / ảo giác)
- **Câu hỏi**: What existing dataset is re-examined and corrected for training?
- **Đáp án chuẩn**: `[' UM Inventory ']` | **Dự đoán**: `The UM Inventory, a public dataset created by researchers from the University of Minnesota.` (F1=0.31)
- **Gold docs**: `['1910.14076#s1p1']` | **Context docs**: `['1910.14076#s7p0', '1910.14076#s1p1', '1910.14076#s1p2', '1910.14076#abs', '1910.14076#s0p2']`

## Phương pháp: `hybrid` (37/50 câu F1 < 0.5)

### 1. `9c33b340aefbc1f15b6eb6fb3e23ee615ce5b570` — **generation_or_hallucination** (Truy hồi đủ bằng chứng (evidence_all = 1) nhưng LLM trả lời sai / ảo giác)
- **Câu hỏi**: How was the spatial aspect of the EEG signal computed?
- **Đáp án chuẩn**: `['we use a CNN BIBREF19 , in particular a four-layered 2D CNN stacking two convolutional and two fully connected hidden layers.', 'They use four-layered 2D CNN and two fully connected hidden layers on the channel covariance matrix to compute the spatial aspect.']` | **Dự đoán**: `The spatial aspect was computed by calculating the channel cross-covariance matrix to capture the joint variability and information transfer among the EEG electrodes.` (F1=0.32)
- **Gold docs**: `['1904.04358#s4p0']` | **Context docs**: `['1904.04358#abs', '1904.04358#s0p1', '1904.04358#s3p0', '1904.04358#s5p0', '1904.04358#s4p0']`

### 2. `61a9ea36ddc37c60d1a51dabcfff9445a2225725` — **wrong_distractor** (Truy hồi nhầm tài liệu nhiễu (không có tài liệu vàng))
- **Câu hỏi**: What news article sources are used?
- **Đáp án chuẩn**: `[' the news external references in Wikipedia']` | **Dự đoán**: `The study uses news references extracted from Wikipedia entity pages, specifically focusing on major news outlets.` (F1=0.30)
- **Gold docs**: `['1703.10344#s0p6']` | **Context docs**: `['1703.10344#s0p3', '1703.10344#abs', '1703.10344#s0p2', '1703.10344#s8p2', '1703.10344#s5p12']`

### 3. `f9f59c171531c452bd2767dc332dc74cadee5120` — **generation_or_hallucination** (Truy hồi đủ bằng chứng (evidence_all = 1) nhưng LLM trả lời sai / ảo giác)
- **Câu hỏi**: How many subjects does the EEG data come from?
- **Đáp án chuẩn**: `['14', '14 participants']` | **Dự đoán**: `The EEG data comes from 14 subjects.` (F1=0.29)
- **Gold docs**: `['1904.04358#s7p0']` | **Context docs**: `['1904.04358#s10p0', '1904.04358#s9p3', '1904.04358#s8p0', '1904.04358#abs', '1904.04358#s7p0']`

### 4. `984fc3e726848f8f13dfe72b89e3770d00c3a1af` — **constraint_or_hop_omission** (Bỏ sót điều kiện / thiếu bước suy luận (0 < evidence_recall < 1))
- **Câu hỏi**: What features are used to represent the novelty of news articles to entity pages?
- **Đáp án chuẩn**: `['KL-divergences of language models for the news article and the already added news references', 'KL divergence between the language model of INLINEFORM5 and articles in INLINEFORM6']` | **Dự đoán**: `unknown` (F1=0.00)
- **Gold docs**: `['1703.10344#s5p14', '1703.10344#s5p15']` | **Context docs**: `['1703.10344#abs', '1703.10344#s1p5', '1703.10344#s5p14', '1703.10344#s12p0', '1703.10344#s0p4']`

### 5. `e431661f17347607c3d3d9764928385a8f3d9650` — **constraint_or_hop_omission** (Bỏ sót điều kiện / thiếu bước suy luận (0 < evidence_recall < 1))
- **Câu hỏi**: By how much did they improve?
- **Đáp án chuẩn**: `['They decrease MAE in 0.34']` | **Dự đoán**: `unknown` (F1=0.00)
- **Gold docs**: `['1707.03569#fig3', '1707.03569#s1p2', '1707.03569#s2p10', '1707.03569#s2p3', '1707.03569#s2p6']` | **Context docs**: `['1707.03569#s2p11', '1707.03569#s3p0', '1707.03569#s2p9', '1707.03569#s2p12', '1707.03569#s2p3']`

### 6. `30e21f5bc1d2f80f422c56d62abca9cd3f2cd4a1` — **wrong_distractor** (Truy hồi nhầm tài liệu nhiễu (không có tài liệu vàng))
- **Câu hỏi**: How do they analyze contextual similaries across datasets?
- **Đáp án chuẩn**: `['They compare the tasks that the datasets are suitable for, average number of answer candidates per question, number of token types, average answer candidate lengths, average question lengths, question-answer word overlap.']` | **Dự đoán**: `They perform an intrinsic analysis regarding contextual similarities, question types, and answer categories.` (F1=0.20)
- **Gold docs**: `['1801.02073#s2p0', '1801.02073#s2p1']` | **Context docs**: `['1801.02073#abs', '1801.02073#s0p2', '1801.02073#s1p2', '1801.02073#s7p0', '1801.02073#s3p0']`

### 7. `cc850bc8245a7ae790e1f59014371d4f35cd46d7` — **wrong_distractor** (Truy hồi nhầm tài liệu nhiễu (không có tài liệu vàng))
- **Câu hỏi**: How do they determine the exact section to use the input article?
- **Đáp án chuẩn**: `['They use a multi-class classifier to determine the section it should be cited']` | **Dự đoán**: `They determine the exact section by using class-based section templates to identify the best-fitting section for the input article.` (F1=0.30)
- **Gold docs**: `['1703.10344#s6p0', '1703.10344#s8p4']` | **Context docs**: `['1703.10344#abs', '1703.10344#s11p9', '1703.10344#s12p0', '1703.10344#s6p7', '1703.10344#s4p0']`

### 8. `3116453e35352a3a90ee5b12246dc7f2e60cfc59` — **wrong_distractor** (Truy hồi nhầm tài liệu nhiễu (không có tài liệu vàng))
- **Câu hỏi**: To what baseline models is proposed model compared?
- **Đáp án chuẩn**: `['support vector machine classifier (SVM), logistic regression classifier (LR), Naive Bayes classifier (NB), random forest (RF), CNN, LSTM , LSTM-soft, LSTM-self']` | **Dự đoán**: `The proposed model is compared to traditional models (including Naïve Bayesian) and neural models (including LSTM with self-attention).` (F1=0.05)
- **Gold docs**: `['1910.14076#s2p0', '1910.14076#s2p1']` | **Context docs**: `['1910.14076#s5p0', '1910.14076#s4p0', '1910.14076#s4p3', '1910.14076#s4p2', '1910.14076#s0p2']`

### 9. `fb1227b3681c69f60eb0539e16c5a8cd784177a7` — **wrong_distractor** (Truy hồi nhầm tài liệu nhiễu (không có tài liệu vàng))
- **Câu hỏi**: What features are used to represent the salience and relative authority of entities?
- **Đáp án chuẩn**: `['Salience features positional features, occurrence frequency and the internal POS structure of the entity and the sentence it occurs in.\nThe relative authority of entity features:   comparative relevance of the news article to the different entities occurring in it.', 'positional features, occurrence frequency, internal POS structure of the entity and the sentence it occurs in, relative entity frequency, centrality measures like PageRank ']` | **Dự đoán**: `Salience is represented by features such as entity frequency in a document, positioning, grammatical function, and internal entity structure. Relative authority is represented by comparing the popularity or frequency of an entity in a whole corpus against the authority of its co-occurring entities in a news article.` (F1=0.46)
- **Gold docs**: `['1703.10344#s5p5', '1703.10344#s5p6', '1703.10344#s5p9']` | **Context docs**: `['1703.10344#s1p5', '1703.10344#s5p29', '1703.10344#s4p1', '1703.10344#s0p4', '1703.10344#s5p1']`

### 10. `dd76130ec5fac477123fe8880472d03fbafddef6` — **constraint_or_hop_omission** (Bỏ sót điều kiện / thiếu bước suy luận (0 < evidence_recall < 1))
- **Câu hỏi**: What is the state of the art described in the paper?
- **Đáp án chuẩn**: `['ELIZA,  PARRY, A.L.I.C.E., Cleverbot']` | **Dự đoán**: `The state of the art involves a combination of research on chatbot creation and the coordination or governance of multi-agent systems, with most context reasoning approaches relying on rules using logics and knowledge bases.` (F1=0.00)
- **Gold docs**: `['1705.01214#s2p0', '1705.01214#s2p1', '1705.01214#s2p2', '1705.01214#s2p3', '1705.01214#s2p4']` | **Context docs**: `['1705.01214#abs', '1705.01214#s3p20', '1705.01214#s3p7', '1705.01214#s6p7', '1705.01214#s2p0']`

### 11. `45a5961a4e1d1c22874c4918e5c98bd3c0a670b3` — **generation_or_hallucination** (Truy hồi đủ bằng chứng (evidence_all = 1) nhưng LLM trả lời sai / ảo giác)
- **Câu hỏi**: How many question types do they find in the datasets analyzed?
- **Đáp án chuẩn**: `['seven ', '7']` | **Dự đoán**: `They find seven question types.` (F1=0.33)
- **Gold docs**: `['1801.02073#s2p2']` | **Context docs**: `['1801.02073#s2p2', '1801.02073#abs', '1801.02073#s0p1', '1801.02073#s2p0', '1801.02073#s1p2']`

### 12. `a9a532399237b514c1227f2d6be8601474e669be` — **generation_or_hallucination** (Truy hồi đủ bằng chứng (evidence_all = 1) nhưng LLM trả lời sai / ảo giác)
- **Câu hỏi**: What existing dataset is re-examined and corrected for training?
- **Đáp án chuẩn**: `[' UM Inventory ']` | **Dự đoán**: `The UM Inventory dataset, a public dataset created by researchers from the University of Minnesota.` (F1=0.29)
- **Gold docs**: `['1910.14076#s1p1']` | **Context docs**: `['1910.14076#abs', '1910.14076#s0p2', '1910.14076#s1p1', '1910.14076#s0p1', '1910.14076#s7p0']`

### 13. `e8f969ffd637b82d04d3be28c51f0f3ca6b3883e` — **generation_or_hallucination** (Truy hồi đủ bằng chứng (evidence_all = 1) nhưng LLM trả lời sai / ảo giác)
- **Câu hỏi**: Which evaluation methods are used?
- **Đáp án chuẩn**: `['Quantitative evaluation methods using ROUGE, Recall, Precision and F1.', 'standard ROGUE metric, Recall, Precision and INLINEFORM0 scores for ROGUE-1,  INLINEFORM2 scores for ROGUE-2 and ROGUE-L']` | **Dự đoán**: `The evaluation methods used are the ROGUE metric (specifically ROGUE-1, ROGUE-2, and ROGUE-L) and human evaluation.` (F1=0.47)
- **Gold docs**: `['1706.01678#s8p0']` | **Context docs**: `['1706.01678#s8p0', '1706.01678#abs', '1706.01678#s0p7', '1706.01678#s11p1', '1706.01678#s15p0']`

### 14. `dfca00be3284cc555a6a4eac4831471fb1f5875b` — **generation_or_hallucination** (Truy hồi đủ bằng chứng (evidence_all = 1) nhưng LLM trả lời sai / ảo giác)
- **Câu hỏi**: How big is dataset for testing?
- **Đáp án chuẩn**: `['30 terms, each term-sanse pair has around 15 samples for testing']` | **Dự đoán**: `The testing dataset consists of 30 abbreviation terms, with each term-sense pair having an average of 14.56 samples and a median of 15 samples.` (F1=0.44)
- **Gold docs**: `['1910.14076#s7p1']` | **Context docs**: `['1910.14076#s1p2', '1910.14076#s7p1', '1910.14076#s7p0', '1910.14076#abs', '1910.14076#s1p1']`

### 15. `2ee715c7c6289669f11a79743a6b2b696073805d` — **constraint_or_hop_omission** (Bỏ sót điều kiện / thiếu bước suy luận (0 < evidence_recall < 1))
- **Câu hỏi**: What baseline model is used?
- **Đáp án chuẩn**: `['For Article-Entity placement, they consider two baselines: the first one using only salience-based features, and the second baseline checks if the entity appears in the title of the article. \n\nFor Article-Section Placement, they consider two baselines: the first picks the section with the highest lexical similarity to the article, and the second one picks the most frequent section.', 'B1. The first baseline uses only the salience-based features by Dunietz and Gillick BIBREF11 ., B2. The second baseline assigns the value relevant to a pair INLINEFORM0 , if and only if INLINEFORM1 appears in the title of INLINEFORM2 .\n\n, S1: Pick the section from template INLINEFORM0 with the highest lexical similarity to INLINEFORM1 : S1 INLINEFORM2, S2: Place the news into the most frequent section in INLINEFORM0']` | **Dự đoán**: `The baseline models mentioned are B1 (based on salience-based features) and S2 (the overall best performing baseline).` (F1=0.20)
- **Gold docs**: `['1703.10344#s11p0', '1703.10344#s11p1', '1703.10344#s11p2', '1703.10344#s11p3', '1703.10344#s5p18', '1703.10344#s5p19', '1703.10344#s5p20', '1703.10344#s5p21']` | **Context docs**: `['1703.10344#s5p20', '1703.10344#s11p10', '1703.10344#s5p24', '1703.10344#s11p6', '1703.10344#s5p29']`

### 16. `a1dac888f63c9efaf159d9bdfde7c938636f07b1` — **constraint_or_hop_omission** (Bỏ sót điều kiện / thiếu bước suy luận (0 < evidence_recall < 1))
- **Câu hỏi**: what dataset is used in this paper?
- **Đáp án chuẩn**: `[' the same datasets as BIBREF7', 'same datasets as BIBREF7']` | **Dự đoán**: `The paper uses Flickr tags, structured environmental data (including numerical features and CORINE/SoilGrids categorical features), and the Natura 2000 dataset.` (F1=0.00)
- **Gold docs**: `['1810.12091#s6p0', '1810.12091#s7p1', '1810.12091#s7p6']` | **Context docs**: `['1810.12091#s6p0', '1810.12091#s3p0', '1810.12091#s11p0', '1810.12091#s7p1', '1810.12091#s7p0']`

### 17. `7561a968470a8936d10e1ba722d2f38b5a9a4d38` — **constraint_or_hop_omission** (Bỏ sót điều kiện / thiếu bước suy luận (0 < evidence_recall < 1))
- **Câu hỏi**: What is the size of the dataset?
- **Đáp án chuẩn**: `['30,000', 'collection of over 30,000 images with 5 crowdsourced descriptions each']` | **Dự đoán**: `The Flickr30K dataset contains over 30,000 images.` (F1=0.37)
- **Gold docs**: `['1605.06083#s0p0', '1605.06083#s0p5']` | **Context docs**: `['1605.06083#s0p0', '1605.06083#s4p0', '1605.06083#abs', '1605.06083#s3p6', '1605.06083#s8p0']`

### 18. `6d4400f45bd97b812e946b8a682b018826e841f1` — **wrong_distractor** (Truy hồi nhầm tài liệu nhiễu (không có tài liệu vàng))
- **Câu hỏi**: Which methods are considered to find examples of biases and unwarranted inferences??
- **Đáp án chuẩn**: `['spot patterns by just looking at a collection of images, tag all descriptions with part-of-speech information, I applied Louvain clustering', 'Looking for adjectives marking the noun "baby" and also looking for most-common adjectives related to certain nouns using POS-tagging']` | **Dự đoán**: `The paper discusses several methods to analyze the data in order to detect biases, though it does not explicitly list specific technical methods beyond this general description.` (F1=0.05)
- **Gold docs**: `['1605.06083#s5p0', '1605.06083#s5p1', '1605.06083#s6p0']` | **Context docs**: `['1605.06083#abs', '1605.06083#s0p5', '1605.06083#s3p0', '1605.06083#s1p0', '1605.06083#s8p0']`

### 19. `b65a83a24fc66728451bb063cf6ec50134c8bfb0` — **wrong_distractor** (Truy hồi nhầm tài liệu nhiễu (không có tài liệu vàng))
- **Câu hỏi**: How are sentences selected from the summary graph?
- **Đáp án chuẩn**: `[' finding the important sentences from the story, extracting the key information from those sentences using their AMR graphs', ' Two methods: first is to simply pick initial few sentences,  second is to capture the relation between the two most important entities  (select the first sentence which contains both these entities).']` | **Dự đoán**: `unknown` (F1=0.00)
- **Gold docs**: `['1706.01678#s5p0', '1706.01678#s5p6']` | **Context docs**: `['1706.01678#s0p5', '1706.01678#s16p0', '1706.01678#s3p0', '1706.01678#abs', '1706.01678#s8p3']`

### 20. `3ddff6b707767c3dd54d7104fe88b628765cae58` — **wrong_distractor** (Truy hồi nhầm tài liệu nhiễu (không có tài liệu vàng))
- **Câu hỏi**: which datasets did they experiment with?
- **Đáp án chuẩn**: `['Universal Dependencies v1.2 treebanks for the following 16 languages: Bulgarian, Croatian, Czech, Danish, English, French, German,\nIndonesian, Italian, Norwegian, Persian, Polish, Portuguese, Slovenian, Spanish, and Swedish', 'Universal Dependencies v1.2 treebanks BIBREF21 , hereafter UD1.2']` | **Dự đoán**: `They experimented with 16 datasets from the multilingual dataset provided during the SPMRL parsing shared task.` (F1=0.05)
- **Gold docs**: `['1606.03676#s2p0', '1606.03676#s2p1']` | **Context docs**: `['1606.03676#s1p3', '1606.03676#s4p1', '1606.03676#s0p5', '1606.03676#abs', '1606.03676#s6p0']`

## Phương pháp: `raptor` (38/50 câu F1 < 0.5)

### 1. `9c33b340aefbc1f15b6eb6fb3e23ee615ce5b570` — **generation_or_hallucination** (Truy hồi đủ bằng chứng (evidence_all = 1) nhưng LLM trả lời sai / ảo giác)
- **Câu hỏi**: How was the spatial aspect of the EEG signal computed?
- **Đáp án chuẩn**: `['we use a CNN BIBREF19 , in particular a four-layered 2D CNN stacking two convolutional and two fully connected hidden layers.', 'They use four-layered 2D CNN and two fully connected hidden layers on the channel covariance matrix to compute the spatial aspect.']` | **Dự đoán**: `The spatial aspect was computed by calculating positive, semi-definite channel cross-covariance (CCV) matrices to capture electrode connectivity.` (F1=0.23)
- **Gold docs**: `['1904.04358#s4p0']` | **Context docs**: `['1904.04358#abs', '1904.04358#s8p0', '1904.04358#s9p3', '1904.04358#s8p1', '1904.04358#s3p0', '1904.04358#s5p1', '1904.04358#s5p0', '1904.04358#s4p0', '1904.04358#s9p0', '1904.04358#s9p1', '1904.04358#s1p0', '1904.04358#s10p0', '1904.04358#s6p0', '1904.04358#s0p1']`

### 2. `dfca00be3284cc555a6a4eac4831471fb1f5875b` — **generation_or_hallucination** (Truy hồi đủ bằng chứng (evidence_all = 1) nhưng LLM trả lời sai / ảo giác)
- **Câu hỏi**: How big is dataset for testing?
- **Đáp án chuẩn**: `['30 terms, each term-sanse pair has around 15 samples for testing']` | **Dự đoán**: `The testing dataset consists of a random selection of 30 terms, with each term-sense pair having an average of 14.56 samples and a median of 15 samples.` (F1=0.41)
- **Gold docs**: `['1910.14076#s7p1']` | **Context docs**: `['1910.14076#s7p1', '1910.14076#s1p2', '1910.14076#s1p1', '1910.14076#s7p0', '1910.14076#abs']`

### 3. `dd76130ec5fac477123fe8880472d03fbafddef6` — **constraint_or_hop_omission** (Bỏ sót điều kiện / thiếu bước suy luận (0 < evidence_recall < 1))
- **Câu hỏi**: What is the state of the art described in the paper?
- **Đáp án chuẩn**: `['ELIZA,  PARRY, A.L.I.C.E., Cleverbot']` | **Dự đoán**: `The state of the art is discussed across three perspectives: types of interactions, types of architecture, and types of context reasoning.` (F1=0.00)
- **Gold docs**: `['1705.01214#s2p0', '1705.01214#s2p1', '1705.01214#s2p2', '1705.01214#s2p3', '1705.01214#s2p4']` | **Context docs**: `['1705.01214#s1p7', '1705.01214#s2p0', '1705.01214#s0p6', '1705.01214#s4p15', '1705.01214#s4p22', '1705.01214#s3p4', '1705.01214#s3p12', '1705.01214#s16p0', '1705.01214#s14p4', '1705.01214#s14p34', '1705.01214#s14p21', '1705.01214#s14p16', '1705.01214#s15p2', '1705.01214#s14p31', '1705.01214#s14p26', '1705.01214#s14p11', '1705.01214#s9p38']`

### 4. `45a5961a4e1d1c22874c4918e5c98bd3c0a670b3` — **generation_or_hallucination** (Truy hồi đủ bằng chứng (evidence_all = 1) nhưng LLM trả lời sai / ảo giác)
- **Câu hỏi**: How many question types do they find in the datasets analyzed?
- **Đáp án chuẩn**: `['seven ', '7']` | **Dự đoán**: `They find seven question types.` (F1=0.33)
- **Gold docs**: `['1801.02073#s2p2']` | **Context docs**: `['1801.02073#s0p1', '1801.02073#s0p2', '1801.02073#s4p0', '1801.02073#s3p0', '1801.02073#s2p2', '1801.02073#abs', '1801.02073#s6p0', '1801.02073#s2p3', '1801.02073#s1p0', '1801.02073#fig4', '1801.02073#s1p4']`

### 5. `f9f59c171531c452bd2767dc332dc74cadee5120` — **generation_or_hallucination** (Truy hồi đủ bằng chứng (evidence_all = 1) nhưng LLM trả lời sai / ảo giác)
- **Câu hỏi**: How many subjects does the EEG data come from?
- **Đáp án chuẩn**: `['14', '14 participants']` | **Dự đoán**: `The EEG data comes from 14 subjects.` (F1=0.29)
- **Gold docs**: `['1904.04358#s7p0']` | **Context docs**: `['1904.04358#s7p0', '1904.04358#s8p0', '1904.04358#s3p0', '1904.04358#abs', '1904.04358#s9p3', '1904.04358#s8p1', '1904.04358#s0p1']`

### 6. `d9b6c61fc6d29ad399d27b931b6cb7b1117b314a` — **wrong_distractor** (Truy hồi nhầm tài liệu nhiễu (không có tài liệu vàng))
- **Câu hỏi**: Where is a question generation model used?
- **Đáp án chuẩn**: `['The question generation model provides each candidate answer with a score by measuring semantic relevance between the question and the generated question based on the semantics of the candidate answer. ', 'framework consisting of both a question answering model and a question generation model']` | **Dự đoán**: `The question generation model is used within the Knowledge Based Machine Reading Comprehension framework to associate natural language phrases with knowledge-based representations.` (F1=0.26)
- **Gold docs**: `['1809.04267#s0p3']` | **Context docs**: `['1809.04267#s7p0', '1809.04267#s8p0', '1809.04267#fig4', '1809.04267#s2p2', '1809.04267#s8p1', '1809.04267#s2p0', '1809.04267#s15p1']`

### 7. `c7b6e6cb997de1660fd24d31759fe6bb21c7863f` — **generation_or_hallucination** (Truy hồi đủ bằng chứng (evidence_all = 1) nhưng LLM trả lời sai / ảo giác)
- **Câu hỏi**: How many electrodes were used on the subject in EEG sessions?
- **Đáp án chuẩn**: `['1913 signals']` | **Dự đoán**: `unknown` (F1=0.00)
- **Gold docs**: `['1904.04358#s8p0']` | **Context docs**: `['1904.04358#s3p0', '1904.04358#s8p0', '1904.04358#abs', '1904.04358#s9p3', '1904.04358#s8p1', '1904.04358#s0p1', '1904.04358#s7p0']`

### 8. `e8f969ffd637b82d04d3be28c51f0f3ca6b3883e` — **generation_or_hallucination** (Truy hồi đủ bằng chứng (evidence_all = 1) nhưng LLM trả lời sai / ảo giác)
- **Câu hỏi**: Which evaluation methods are used?
- **Đáp án chuẩn**: `['Quantitative evaluation methods using ROUGE, Recall, Precision and F1.', 'standard ROGUE metric, Recall, Precision and INLINEFORM0 scores for ROGUE-1,  INLINEFORM2 scores for ROGUE-2 and ROGUE-L']` | **Dự đoán**: `The evaluation methods used are the ROUGE metric (specifically ROUGE-1, ROUGE-2, and ROUGE-L) and human evaluation.` (F1=0.35)
- **Gold docs**: `['1706.01678#s8p0']` | **Context docs**: `['1706.01678#s8p0', '1706.01678#s7p0', '1706.01678#s8p2', '1706.01678#s0p7', '1706.01678#abs', '1706.01678#s17p0', '1706.01678#s16p0', '1706.01678#s3p0', '1706.01678#s0p5', '1706.01678#s7p2', '1706.01678#s0p1', '1706.01678#s0p2', '1706.01678#s15p1', '1706.01678#s5p4', '1706.01678#s0p6', '1706.01678#s0p0', '1706.01678#s15p2', '1706.01678#s11p1']`

### 9. `a1dac888f63c9efaf159d9bdfde7c938636f07b1` — **constraint_or_hop_omission** (Bỏ sót điều kiện / thiếu bước suy luận (0 < evidence_recall < 1))
- **Câu hỏi**: what dataset is used in this paper?
- **Đáp án chuẩn**: `[' the same datasets as BIBREF7', 'same datasets as BIBREF7']` | **Dự đoán**: `The paper uses the Natura 2000 dataset for species distribution prediction and the ScenicOrNot crowdsourced dataset for landscape beauty prediction.` (F1=0.00)
- **Gold docs**: `['1810.12091#s6p0', '1810.12091#s7p1', '1810.12091#s7p6']` | **Context docs**: `['1810.12091#s10p1', '1810.12091#s0p2', '1810.12091#s0p3', '1810.12091#s10p2', '1810.12091#fig2', '1810.12091#s7p6', '1810.12091#s7p1', '1810.12091#s5p4', '1810.12091#s0p4', '1810.12091#s2p3', '1810.12091#fig1', '1810.12091#s7p0', '1810.12091#fig0', '1810.12091#s3p0', '1810.12091#s11p0', '1810.12091#s12p0', '1810.12091#abs', '1810.12091#s7p4']`

### 10. `37edc25e39515ffc2d92115d2fcd9e6ceb18898b` — **constraint_or_hop_omission** (Bỏ sót điều kiện / thiếu bước suy luận (0 < evidence_recall < 1))
- **Câu hỏi**: What was the baseline?
- **Đáp án chuẩn**: `['SVMs, LR, BIBREF2', 'SVM INLINEFORM0, SVM INLINEFORM1, LR INLINEFORM2, MaxEnt']` | **Dự đoán**: `The baseline systems were SVMs (linear kernel, one-vs-rest and Crammer-Singer strategy) and Logistic Regression models.` (F1=0.12)
- **Gold docs**: `['1707.03569#fig3', '1707.03569#s2p10', '1707.03569#s2p6', '1707.03569#s2p8']` | **Context docs**: `['1707.03569#s2p11', '1707.03569#s2p12', '1707.03569#s2p10', '1707.03569#s2p9', '1707.03569#s2p3', '1707.03569#s2p5', '1707.03569#s2p7', '1707.03569#s2p6']`

### 11. `6d4400f45bd97b812e946b8a682b018826e841f1` — **constraint_or_hop_omission** (Bỏ sót điều kiện / thiếu bước suy luận (0 < evidence_recall < 1))
- **Câu hỏi**: Which methods are considered to find examples of biases and unwarranted inferences??
- **Đáp án chuẩn**: `['spot patterns by just looking at a collection of images, tag all descriptions with part-of-speech information, I applied Louvain clustering', 'Looking for adjectives marking the noun "baby" and also looking for most-common adjectives related to certain nouns using POS-tagging']` | **Dự đoán**: `Methods include using a browser-based annotation tool, part-of-speech tagging, and leveraging Flickr30K Entities alongside coreference annotations and Louvain clustering.` (F1=0.16)
- **Gold docs**: `['1605.06083#s5p0', '1605.06083#s5p1', '1605.06083#s6p0']` | **Context docs**: `['1605.06083#s0p5', '1605.06083#s1p0', '1605.06083#s2p3', '1605.06083#s2p0', '1605.06083#s2p2', '1605.06083#s3p0', '1605.06083#s7p0', '1605.06083#s8p1', '1605.06083#s6p0', '1605.06083#s4p0']`

### 12. `2ee715c7c6289669f11a79743a6b2b696073805d` — **constraint_or_hop_omission** (Bỏ sót điều kiện / thiếu bước suy luận (0 < evidence_recall < 1))
- **Câu hỏi**: What baseline model is used?
- **Đáp án chuẩn**: `['For Article-Entity placement, they consider two baselines: the first one using only salience-based features, and the second baseline checks if the entity appears in the title of the article. \n\nFor Article-Section Placement, they consider two baselines: the first picks the section with the highest lexical similarity to the article, and the second one picks the most frequent section.', 'B1. The first baseline uses only the salience-based features by Dunietz and Gillick BIBREF11 ., B2. The second baseline assigns the value relevant to a pair INLINEFORM0 , if and only if INLINEFORM1 appears in the title of INLINEFORM2 .\n\n, S1: Pick the section from template INLINEFORM0 with the highest lexical similarity to INLINEFORM1 : S1 INLINEFORM2, S2: Place the news into the most frequent section in INLINEFORM0']` | **Dự đoán**: `The baseline models used are B1 (based on entity salience features), S1 (based on lexical similarity), and S2.` (F1=0.23)
- **Gold docs**: `['1703.10344#s11p0', '1703.10344#s11p1', '1703.10344#s11p2', '1703.10344#s11p3', '1703.10344#s5p18', '1703.10344#s5p19', '1703.10344#s5p20', '1703.10344#s5p21']` | **Context docs**: `['1703.10344#s5p20', '1703.10344#s5p5', '1703.10344#s5p29', '1703.10344#s1p5', '1703.10344#s5p26', '1703.10344#s11p10', '1703.10344#s11p6', '1703.10344#s11p9', '1703.10344#s5p25']`

### 13. `b65a83a24fc66728451bb063cf6ec50134c8bfb0` — **generation_or_hallucination** (Truy hồi đủ bằng chứng (evidence_all = 1) nhưng LLM trả lời sai / ảo giác)
- **Câu hỏi**: How are sentences selected from the summary graph?
- **Đáp án chuẩn**: `[' finding the important sentences from the story, extracting the key information from those sentences using their AMR graphs', ' Two methods: first is to simply pick initial few sentences,  second is to capture the relation between the two most important entities  (select the first sentence which contains both these entities).']` | **Dự đoán**: `unknown` (F1=0.00)
- **Gold docs**: `['1706.01678#s5p0', '1706.01678#s5p6']` | **Context docs**: `['1706.01678#s0p5', '1706.01678#s5p0', '1706.01678#s5p6', '1706.01678#s5p3', '1706.01678#s5p8', '1706.01678#s5p1', '1706.01678#s5p7', '1706.01678#s5p2', '1706.01678#s8p3', '1706.01678#s16p0', '1706.01678#s5p4']`

### 14. `e431661f17347607c3d3d9764928385a8f3d9650` — **constraint_or_hop_omission** (Bỏ sót điều kiện / thiếu bước suy luận (0 < evidence_recall < 1))
- **Câu hỏi**: By how much did they improve?
- **Đáp án chuẩn**: `['They decrease MAE in 0.34']` | **Dự đoán**: `unknown` (F1=0.00)
- **Gold docs**: `['1707.03569#fig3', '1707.03569#s1p2', '1707.03569#s2p10', '1707.03569#s2p3', '1707.03569#s2p6']` | **Context docs**: `['1707.03569#s2p11', '1707.03569#s2p2', '1707.03569#s2p10', '1707.03569#s0p3', '1707.03569#s2p9']`

### 15. `cc850bc8245a7ae790e1f59014371d4f35cd46d7` — **wrong_distractor** (Truy hồi nhầm tài liệu nhiễu (không có tài liệu vàng))
- **Câu hỏi**: How do they determine the exact section to use the input article?
- **Đáp án chuẩn**: `['They use a multi-class classifier to determine the section it should be cited']` | **Dự đoán**: `They determine the correct section by measuring the overall fit of the news article to sections within a pre-determined section template based on the entity's class.` (F1=0.25)
- **Gold docs**: `['1703.10344#s6p0', '1703.10344#s8p4']` | **Context docs**: `['1703.10344#s6p7', '1703.10344#s6p3', '1703.10344#s3p5', '1703.10344#s4p1', '1703.10344#s11p5']`

### 16. `fb1227b3681c69f60eb0539e16c5a8cd784177a7` — **constraint_or_hop_omission** (Bỏ sót điều kiện / thiếu bước suy luận (0 < evidence_recall < 1))
- **Câu hỏi**: What features are used to represent the salience and relative authority of entities?
- **Đáp án chuẩn**: `['Salience features positional features, occurrence frequency and the internal POS structure of the entity and the sentence it occurs in.\nThe relative authority of entity features:   comparative relevance of the news article to the different entities occurring in it.', 'positional features, occurrence frequency, internal POS structure of the entity and the sentence it occurs in, relative entity frequency, centrality measures like PageRank ']` | **Dự đoán**: `Salience is represented by positional placement, occurrence frequency, and internal POS structure, while relative authority is measured by comparing an entity's popularity (frequency of mention in a corpus) with the authority of its co-occurring entities.` (F1=0.43)
- **Gold docs**: `['1703.10344#s5p5', '1703.10344#s5p6', '1703.10344#s5p9']` | **Context docs**: `['1703.10344#s5p29', '1703.10344#s1p5', '1703.10344#s5p5', '1703.10344#s5p20', '1703.10344#s5p1']`

### 17. `d571e0b0f402a3d36fb30d70cdcd2911df883bc7` — **generation_or_hallucination** (Truy hồi đủ bằng chứng (evidence_all = 1) nhưng LLM trả lời sai / ảo giác)
- **Câu hỏi**: Is the system tested on low-resource languages?
- **Đáp án chuẩn**: `['yes']` | **Dự đoán**: `Yes, the system is evaluated on six languages, and the research aims to enable zero-shot transfer from high-resource languages to low-resource ones.` (F1=0.00)
- **Gold docs**: `['2002.07306#s8p0']` | **Context docs**: `['2002.07306#abs', '2002.07306#s19p0', '2002.07306#s7p0', '2002.07306#s8p0', '2002.07306#s13p3', '2002.07306#s8p2', '2002.07306#s0p3', '2002.07306#s16p0', '2002.07306#s0p1', '2002.07306#s14p0', '2002.07306#s0p5', '2002.07306#s0p0', '2002.07306#s0p4', '2002.07306#fig1', '2002.07306#s8p3', '2002.07306#s12p0', '2002.07306#s11p0', '2002.07306#s11p2', '2002.07306#s11p1']`

### 18. `ce2b921e4442a21555d65d8ce4ef7e3bde931dfc` — **wrong_distractor** (Truy hồi nhầm tài liệu nhiễu (không có tài liệu vàng))
- **Câu hỏi**: What languages are the model transferred to?
- **Đáp án chuẩn**: `['French (fr), Russian (ru), Arabic (ar), Chinese (zh), Hindi (hi), and Vietnamese (vi)']` | **Dự đoán**: `The provided context does not specify the names of the six languages, only that the models were evaluated on six languages.` (F1=0.00)
- **Gold docs**: `['2002.07306#s8p0']` | **Context docs**: `['2002.07306#s0p1', '2002.07306#abs', '2002.07306#s0p2', '2002.07306#s0p0', '2002.07306#s0p4']`

### 19. `57f23dfc264feb62f45d9a9e24c60bd73d7fe563` — **constraint_or_hop_omission** (Bỏ sót điều kiện / thiếu bước suy luận (0 < evidence_recall < 1))
- **Câu hỏi**: what is the size of the augmented dataset?
- **Đáp án chuẩn**: `['609']` | **Dự đoán**: `unknown` (F1=0.00)
- **Gold docs**: `['1811.12254#fig0', '1811.12254#fig3', '1811.12254#s1p1', '1811.12254#s3p1', '1811.12254#s7p2']` | **Context docs**: `['1811.12254#s9p0', '1811.12254#abs', '1811.12254#s5p1', '1811.12254#s8p1', '1811.12254#s9p1', '1811.12254#s7p2', '1811.12254#s9p2', '1811.12254#s13p0', '1811.12254#s6p5', '1811.12254#s12p1', '1811.12254#s12p0', '1811.12254#fig3', '1811.12254#fig0', '1811.12254#fig4', '1811.12254#s1p1', '1811.12254#s6p1', '1811.12254#fig2', '1811.12254#s11p0', '1811.12254#s0p3', '1811.12254#s6p4', '1811.12254#s8p3']`

### 20. `61a9ea36ddc37c60d1a51dabcfff9445a2225725` — **generation_or_hallucination** (Truy hồi đủ bằng chứng (evidence_all = 1) nhưng LLM trả lời sai / ảo giác)
- **Câu hỏi**: What news article sources are used?
- **Đáp án chuẩn**: `[' the news external references in Wikipedia']` | **Dự đoán**: `The news article sources are major news outlets, identified by extracting base URLs from news references found in Wikipedia entity pages.` (F1=0.32)
- **Gold docs**: `['1703.10344#s0p6']` | **Context docs**: `['1703.10344#s0p2', '1703.10344#s8p2', '1703.10344#s0p6', '1703.10344#s12p1', '1703.10344#abs', '1703.10344#s0p3', '1703.10344#s7p4', '1703.10344#s0p4', '1703.10344#s8p0', '1703.10344#s1p4', '1703.10344#s1p0', '1703.10344#s0p1', '1703.10344#s7p1', '1703.10344#s5p13']`

## Phương pháp: `raptor_hybrid` (40/50 câu F1 < 0.5)

### 1. `37edc25e39515ffc2d92115d2fcd9e6ceb18898b` — **constraint_or_hop_omission** (Bỏ sót điều kiện / thiếu bước suy luận (0 < evidence_recall < 1))
- **Câu hỏi**: What was the baseline?
- **Đáp án chuẩn**: `['SVMs, LR, BIBREF2', 'SVM INLINEFORM0, SVM INLINEFORM1, LR INLINEFORM2, MaxEnt']` | **Dự đoán**: `The baseline systems consist of Support Vector Machines (SVMs), Logistic Regressions (LRs), and the nbow+ representation, which relies on unigrams.` (F1=0.10)
- **Gold docs**: `['1707.03569#fig3', '1707.03569#s2p10', '1707.03569#s2p6', '1707.03569#s2p8']` | **Context docs**: `['1707.03569#s2p12', '1707.03569#s2p11', '1707.03569#s2p10', '1707.03569#s2p3', '1707.03569#s2p5', '1707.03569#s2p7', '1707.03569#s2p6', '1707.03569#s1p2']`

### 2. `dd76130ec5fac477123fe8880472d03fbafddef6` — **constraint_or_hop_omission** (Bỏ sót điều kiện / thiếu bước suy luận (0 < evidence_recall < 1))
- **Câu hỏi**: What is the state of the art described in the paper?
- **Đáp án chuẩn**: `['ELIZA,  PARRY, A.L.I.C.E., Cleverbot']` | **Dự đoán**: `The state of the art is analyzed across three perspectives: types of interactions, types of architecture (symbolic reduction, divide and conquer, synonyms, keyword detection, and conditionals), and types of context reasoning. Approaches predominantly use rule-oriented architectures based on logics and knowledge bases, such as First-Order Logic, to answer queries.` (F1=0.00)
- **Gold docs**: `['1705.01214#s2p0', '1705.01214#s2p1', '1705.01214#s2p2', '1705.01214#s2p3', '1705.01214#s2p4']` | **Context docs**: `['1705.01214#s1p7', '1705.01214#s2p0', '1705.01214#s0p6', '1705.01214#s4p15', '1705.01214#s4p22', '1705.01214#s3p4', '1705.01214#s3p12', '1705.01214#s4p10', '1705.01214#s4p17', '1705.01214#s4p12', '1705.01214#s4p1', '1705.01214#s6p24', '1705.01214#s4p18', '1705.01214#s6p23', '1705.01214#s4p14', '1705.01214#s4p0', '1705.01214#s4p4', '1705.01214#s6p25', '1705.01214#s6p1', '1705.01214#s4p8', '1705.01214#s4p21', '1705.01214#s6p19', '1705.01214#s6p26', '1705.01214#s4p16', '1705.01214#s4p20', '1705.01214#s6p2', '1705.01214#s6p5', '1705.01214#s6p17', '1705.01214#s6p18', '1705.01214#s6p4', '1705.01214#s6p3', '1705.01214#s6p7', '1705.01214#s6p27', '1705.01214#s6p8']`

### 3. `46227b4265f1d300a5ed71bf40822829de662bc2` — **wrong_distractor** (Truy hồi nhầm tài liệu nhiễu (không có tài liệu vàng))
- **Câu hỏi**: What dataset is used in this paper?
- **Đáp án chuẩn**: `['AMR Bank, CNN-Dailymail', 'AMR Bank BIBREF10, CNN-Dailymail ( BIBREF11 BIBREF12 )']` | **Dự đoán**: `The paper uses the non-anonymized version of the CNN-Dailymail corpus.` (F1=0.20)
- **Gold docs**: `['1706.01678#s2p0']` | **Context docs**: `['1706.01678#s0p7', '1706.01678#s2p1', '1706.01678#s15p1', '1706.01678#s7p1', '1706.01678#s15p2', '1706.01678#s0p6', '1706.01678#s5p4', '1706.01678#s0p2', '1706.01678#s0p0', '1706.01678#s0p1']`

### 4. `37f8c034a14c7b4d0ab2e0ed1b827cc0eaa71ac6` — **wrong_distractor** (Truy hồi nhầm tài liệu nhiễu (không có tài liệu vàng))
- **Câu hỏi**: What metrics are used for evaluation?
- **Đáp án chuẩn**: `['translation probabilities, Labeled Attachment Scores (LAS)', 'accuracy, Labeled Attachment Scores (LAS)']` | **Dự đoán**: `The metrics used for evaluation are LAS (Labeled Attachment Score), UAS (Unlabeled Attachment Score), and accuracy.` (F1=0.40)
- **Gold docs**: `['2002.07306#s10p0', '2002.07306#s13p0', '2002.07306#s14p0']` | **Context docs**: `['2002.07306#fig2', '2002.07306#fig6', '2002.07306#fig5', '2002.07306#fig4', '2002.07306#s11p0', '2002.07306#s17p1']`

### 5. `984fc3e726848f8f13dfe72b89e3770d00c3a1af` — **constraint_or_hop_omission** (Bỏ sót điều kiện / thiếu bước suy luận (0 < evidence_recall < 1))
- **Câu hỏi**: What features are used to represent the novelty of news articles to entity pages?
- **Đáp án chuẩn**: `['KL-divergences of language models for the news article and the already added news references', 'KL divergence between the language model of INLINEFORM5 and articles in INLINEFORM6']` | **Dự đoán**: `The novelty is measured by the KL divergence between the language model of the news article and existing articles, combined with the entity overlap between the news article and the entity page.` (F1=0.44)
- **Gold docs**: `['1703.10344#s5p14', '1703.10344#s5p15']` | **Context docs**: `['1703.10344#s1p5', '1703.10344#s5p15', '1703.10344#s1p2', '1703.10344#s12p0']`

### 6. `a9337636b52de375c852682a2561af2c1db5ec63` — **wrong_distractor** (Truy hồi nhầm tài liệu nhiễu (không có tài liệu vàng))
- **Câu hỏi**: Do they employ their indexing-based method to create a sample of a QA Wikipedia dataset?
- **Đáp án chuẩn**: `['yes', 'no']` | **Dự đoán**: `Yes, they use an indexing-based method to create a silver-standard answer retrieval dataset from the entire Wikipedia.` (F1=0.00)
- **Gold docs**: `['1801.02073#s3p2']` | **Context docs**: `['1801.02073#abs', '1801.02073#s1p0', '1801.02073#s2p3', '1801.02073#fig4', '1801.02073#s6p0', '1801.02073#s3p0', '1801.02073#s0p1', '1801.02073#s0p2', '1801.02073#s4p0', '1801.02073#s1p1']`

### 7. `3e432d71512ffbd790a482c716e7079ee78ce732` — **wrong_distractor** (Truy hồi nhầm tài liệu nhiễu (không có tài liệu vàng))
- **Câu hỏi**: What datasets are used?
- **Đáp án chuẩn**: `['Custom dataset with user questions; set of documents, twitter posts and news articles, all related to finance.', 'a self-collected financial intents dataset in Portuguese']` | **Dự đoán**: `unknown` (F1=0.00)
- **Gold docs**: `['1705.01214#s12p62', '1705.01214#s12p64']` | **Context docs**: `['1705.01214#s5p1', '1705.01214#s6p9', '1705.01214#s6p20', '1705.01214#s6p16', '1705.01214#s9p29', '1705.01214#s4p6', '1705.01214#s4p10', '1705.01214#s0p4', '1705.01214#s3p1', '1705.01214#s0p3', '1705.01214#s7p0', '1705.01214#s3p3', '1705.01214#s2p4', '1705.01214#s0p2', '1705.01214#s3p8', '1705.01214#fig3', '1705.01214#s3p19', '1705.01214#fig2', '1705.01214#s3p2']`

### 8. `26c2e1eb12143d985e4fb50543cf0d1eb4395e67` — **constraint_or_hop_omission** (Bỏ sót điều kiện / thiếu bước suy luận (0 < evidence_recall < 1))
- **Câu hỏi**: What biases are found in the dataset?
- **Đáp án chuẩn**: `['Ethnic bias', 'adjectives are used to create “more narrow labels [or subtypes] for individuals who do not fit with general social category expectations”']` | **Dự đoán**: `The dataset contains linguistic biases, where annotators' word choices reflect stereotypical expectancies, and unwarranted inferences, where annotators expand descriptions based on their own experiences and world knowledge. These include gender-based stereotypes regarding leadership roles and systematic differences in ethnicity marking.` (F1=0.00)
- **Gold docs**: `['1605.06083#s2p2', '1605.06083#s5p0', '1605.06083#s5p2']` | **Context docs**: `['1605.06083#abs', '1605.06083#s0p4', '1605.06083#s8p0', '1605.06083#s5p2', '1605.06083#s0p0', '1605.06083#s9p0', '1605.06083#s0p2', '1605.06083#s0p3', '1605.06083#s0p1']`

### 9. `3116453e35352a3a90ee5b12246dc7f2e60cfc59` — **constraint_or_hop_omission** (Bỏ sót điều kiện / thiếu bước suy luận (0 < evidence_recall < 1))
- **Câu hỏi**: To what baseline models is proposed model compared?
- **Đáp án chuẩn**: `['support vector machine classifier (SVM), logistic regression classifier (LR), Naive Bayes classifier (NB), random forest (RF), CNN, LSTM , LSTM-soft, LSTM-self']` | **Dự đoán**: `The proposed model is compared to traditional models (including Naïve Bayesian) and deep models (including LSTM-self and Doc2vec).` (F1=0.05)
- **Gold docs**: `['1910.14076#s2p0', '1910.14076#s2p1']` | **Context docs**: `['1910.14076#s4p0', '1910.14076#s2p0', '1910.14076#abs', '1910.14076#s4p3', '1910.14076#s0p2']`

### 10. `c7b6e6cb997de1660fd24d31759fe6bb21c7863f` — **generation_or_hallucination** (Truy hồi đủ bằng chứng (evidence_all = 1) nhưng LLM trả lời sai / ảo giác)
- **Câu hỏi**: How many electrodes were used on the subject in EEG sessions?
- **Đáp án chuẩn**: `['1913 signals']` | **Dự đoán**: `unknown` (F1=0.00)
- **Gold docs**: `['1904.04358#s8p0']` | **Context docs**: `['1904.04358#s3p0', '1904.04358#s8p0', '1904.04358#abs', '1904.04358#s9p3', '1904.04358#s8p1', '1904.04358#s0p1']`

### 11. `cc850bc8245a7ae790e1f59014371d4f35cd46d7` — **wrong_distractor** (Truy hồi nhầm tài liệu nhiễu (không có tài liệu vàng))
- **Câu hỏi**: How do they determine the exact section to use the input article?
- **Đáp án chuẩn**: `['They use a multi-class classifier to determine the section it should be cited']` | **Dự đoán**: `They determine the exact section by using class-based section templates constructed from entities of the same class and evaluating the fit of the news article against these sections.` (F1=0.17)
- **Gold docs**: `['1703.10344#s6p0', '1703.10344#s8p4']` | **Context docs**: `['1703.10344#s6p7', '1703.10344#abs', '1703.10344#s12p0', '1703.10344#s6p9', '1703.10344#s0p5']`

### 12. `326588b1de9ba0fd049ab37c907e6e5413e14acd` — **generation_or_hallucination** (Truy hồi đủ bằng chứng (evidence_all = 1) nhưng LLM trả lời sai / ảo giác)
- **Câu hỏi**: what state of the art methods did they compare with?
- **Đáp án chuẩn**: `['OpenNMT, PBMT-R, Hybrid, SBMT-SARI, Dress']` | **Dự đoán**: `They compared their method against PBMT-R, Hybrid, and SBMT-SARI.` (F1=0.43)
- **Gold docs**: `['1810.04428#s5p4', '1810.04428#s5p5']` | **Context docs**: `['1810.04428#s5p3', '1810.04428#s5p7', '1810.04428#s5p6', '1810.04428#s0p1', '1810.04428#s5p0', '1810.04428#s1p2', '1810.04428#s5p5', '1810.04428#s4p0', '1810.04428#s6p0', '1810.04428#s0p2', '1810.04428#fig0', '1810.04428#abs', '1810.04428#s5p4', '1810.04428#s1p1', '1810.04428#s3p0']`

### 13. `fb1227b3681c69f60eb0539e16c5a8cd784177a7` — **constraint_or_hop_omission** (Bỏ sót điều kiện / thiếu bước suy luận (0 < evidence_recall < 1))
- **Câu hỏi**: What features are used to represent the salience and relative authority of entities?
- **Đáp án chuẩn**: `['Salience features positional features, occurrence frequency and the internal POS structure of the entity and the sentence it occurs in.\nThe relative authority of entity features:   comparative relevance of the news article to the different entities occurring in it.', 'positional features, occurrence frequency, internal POS structure of the entity and the sentence it occurs in, relative entity frequency, centrality measures like PageRank ']` | **Dự đoán**: `Salience is represented by features such as positional placement, occurrence frequency, and internal POS structure, while relative authority is determined by comparing the popularity or noteworthiness of entities in the real world.` (F1=0.44)
- **Gold docs**: `['1703.10344#s5p5', '1703.10344#s5p6', '1703.10344#s5p9']` | **Context docs**: `['1703.10344#s5p29', '1703.10344#s1p5', '1703.10344#s5p5', '1703.10344#s5p20', '1703.10344#s0p4', '1703.10344#s5p12', '1703.10344#s5p8', '1703.10344#s5p11']`

### 14. `d9b6c61fc6d29ad399d27b931b6cb7b1117b314a` — **wrong_distractor** (Truy hồi nhầm tài liệu nhiễu (không có tài liệu vàng))
- **Câu hỏi**: Where is a question generation model used?
- **Đáp án chuẩn**: `['The question generation model provides each candidate answer with a score by measuring semantic relevance between the question and the generated question based on the semantics of the candidate answer. ', 'framework consisting of both a question answering model and a question generation model']` | **Dự đoán**: `The question generation model is used within the Knowledge Based Machine Reading Comprehension framework to associate natural language phrases with knowledge-based representations.` (F1=0.26)
- **Gold docs**: `['1809.04267#s0p3']` | **Context docs**: `['1809.04267#s7p0', '1809.04267#s8p7', '1809.04267#s2p2', '1809.04267#s8p1', '1809.04267#s2p0', '1809.04267#s15p1', '1809.04267#s4p1']`

### 15. `b65a83a24fc66728451bb063cf6ec50134c8bfb0` — **generation_or_hallucination** (Truy hồi đủ bằng chứng (evidence_all = 1) nhưng LLM trả lời sai / ảo giác)
- **Câu hỏi**: How are sentences selected from the summary graph?
- **Đáp án chuẩn**: `[' finding the important sentences from the story, extracting the key information from those sentences using their AMR graphs', ' Two methods: first is to simply pick initial few sentences,  second is to capture the relation between the two most important entities  (select the first sentence which contains both these entities).']` | **Dự đoán**: `unknown` (F1=0.00)
- **Gold docs**: `['1706.01678#s5p0', '1706.01678#s5p6']` | **Context docs**: `['1706.01678#s0p5', '1706.01678#s8p3', '1706.01678#s5p0', '1706.01678#s5p6', '1706.01678#s5p3', '1706.01678#s5p8', '1706.01678#s5p1', '1706.01678#s5p7', '1706.01678#s5p2', '1706.01678#s16p0', '1706.01678#s0p4']`

### 16. `9b4dc790e4ff49562992aae4fad3a38621fadd8b` — **generation_or_hallucination** (Truy hồi đủ bằng chứng (evidence_all = 1) nhưng LLM trả lời sai / ảo giác)
- **Câu hỏi**: what are the existing approaches?
- **Đáp án chuẩn**: `['BOW-Tags, BOW-KL(Tags), BOW-All, GloVe']` | **Dự đoán**: `Existing approaches include using principal component analysis and stacked autoencoders for neighborhood attributes, combining geographic coordinates with word embeddings, and using word embedding models like Skip-gram to learn Point-of-Interest representations from visit sequences.` (F1=0.00)
- **Gold docs**: `['1810.12091#s9p0']` | **Context docs**: `['1810.12091#s7p0', '1810.12091#s3p0', '1810.12091#s2p3', '1810.12091#abs', '1810.12091#s7p4', '1810.12091#s0p4', '1810.12091#s10p1', '1810.12091#s12p0', '1810.12091#s11p0', '1810.12091#fig0', '1810.12091#fig1', '1810.12091#s2p2', '1810.12091#s2p0', '1810.12091#s2p1', '1810.12091#s1p0', '1810.12091#s9p0', '1810.12091#s5p9', '1810.12091#s5p10', '1810.12091#s8p0', '1810.12091#s5p1', '1810.12091#s5p5', '1810.12091#s5p6']`

### 17. `a712718e6596ba946f29a99838d82f95b9ebb1ce` — **wrong_distractor** (Truy hồi nhầm tài liệu nhiễu (không có tài liệu vàng))
- **Câu hỏi**: How big are improvements of small-scale unbalanced datasets when sentence representation is enhanced with topic information?
- **Đáp án chuẩn**: `['7.36% on accuracy and 9.69% on F1 score', 'it has 0.024 improvement in accuracy comparing to ELMO Only and  0.006 improvement in F1 score  comparing to ELMO Only too']` | **Dự đoán**: `Enhancing the sentence representation with topic information improves performance on small-scale unbalanced training datasets by a large margin.` (F1=0.08)
- **Gold docs**: `['1910.14076#fig1', '1910.14076#s4p2']` | **Context docs**: `['1910.14076#abs', '1910.14076#s0p2', '1910.14076#s0p1', '1910.14076#s3p2', '1910.14076#s5p0', '1910.14076#s0p0', '1910.14076#fig0', '1910.14076#s7p0', '1910.14076#s4p3', '1910.14076#s7p1', '1910.14076#s1p1', '1910.14076#s1p2']`

### 18. `9c33b340aefbc1f15b6eb6fb3e23ee615ce5b570` — **generation_or_hallucination** (Truy hồi đủ bằng chứng (evidence_all = 1) nhưng LLM trả lời sai / ảo giác)
- **Câu hỏi**: How was the spatial aspect of the EEG signal computed?
- **Đáp án chuẩn**: `['we use a CNN BIBREF19 , in particular a four-layered 2D CNN stacking two convolutional and two fully connected hidden layers.', 'They use four-layered 2D CNN and two fully connected hidden layers on the channel covariance matrix to compute the spatial aspect.']` | **Dự đoán**: `The spatial aspect was computed by calculating positive, semi-definite channel cross-covariance (CCV) matrices to capture electrode connectivity.` (F1=0.23)
- **Gold docs**: `['1904.04358#s4p0']` | **Context docs**: `['1904.04358#s0p1', '1904.04358#s3p0', '1904.04358#s5p1', '1904.04358#s5p0', '1904.04358#s4p0', '1904.04358#s9p0', '1904.04358#s9p1', '1904.04358#s8p0', '1904.04358#s9p3']`

### 19. `30e21f5bc1d2f80f422c56d62abca9cd3f2cd4a1` — **wrong_distractor** (Truy hồi nhầm tài liệu nhiễu (không có tài liệu vàng))
- **Câu hỏi**: How do they analyze contextual similaries across datasets?
- **Đáp án chuẩn**: `['They compare the tasks that the datasets are suitable for, average number of answer candidates per question, number of token types, average answer candidate lengths, average question lengths, question-answer word overlap.']` | **Dự đoán**: `They perform an intrinsic analysis of the corpora by examining contextual similarities, question types, and answer categories.` (F1=0.23)
- **Gold docs**: `['1801.02073#s2p0', '1801.02073#s2p1']` | **Context docs**: `['1801.02073#s0p2', '1801.02073#s3p0', '1801.02073#s7p0', '1801.02073#s1p2', '1801.02073#abs']`

### 20. `3ddff6b707767c3dd54d7104fe88b628765cae58` — **wrong_distractor** (Truy hồi nhầm tài liệu nhiễu (không có tài liệu vàng))
- **Câu hỏi**: which datasets did they experiment with?
- **Đáp án chuẩn**: `['Universal Dependencies v1.2 treebanks for the following 16 languages: Bulgarian, Croatian, Czech, Danish, English, French, German,\nIndonesian, Italian, Norwegian, Persian, Polish, Portuguese, Slovenian, Spanish, and Swedish', 'Universal Dependencies v1.2 treebanks BIBREF21 , hereafter UD1.2']` | **Dự đoán**: `They experimented with datasets covering 16 languages.` (F1=0.12)
- **Gold docs**: `['1606.03676#s2p0', '1606.03676#s2p1']` | **Context docs**: `['1606.03676#s5p0', '1606.03676#abs', '1606.03676#s4p0', '1606.03676#s6p1', '1606.03676#s6p2', '1606.03676#s4p1', '1606.03676#s5p1', '1606.03676#s6p0', '1606.03676#fig3', '1606.03676#fig2', '1606.03676#s5p2']`

## Phương pháp: `raptor_traversal` (39/50 câu F1 < 0.5)

### 1. `e8f969ffd637b82d04d3be28c51f0f3ca6b3883e` — **generation_or_hallucination** (Truy hồi đủ bằng chứng (evidence_all = 1) nhưng LLM trả lời sai / ảo giác)
- **Câu hỏi**: Which evaluation methods are used?
- **Đáp án chuẩn**: `['Quantitative evaluation methods using ROUGE, Recall, Precision and F1.', 'standard ROGUE metric, Recall, Precision and INLINEFORM0 scores for ROGUE-1,  INLINEFORM2 scores for ROGUE-2 and ROGUE-L']` | **Dự đoán**: `The evaluation methods used are the ROUGE metric (specifically ROUGE-1, ROUGE-2, and ROUGE-L) and human evaluation.` (F1=0.35)
- **Gold docs**: `['1706.01678#s8p0']` | **Context docs**: `['1706.01678#s8p0', '1706.01678#s7p0', '1706.01678#s8p2', '1706.01678#s0p7', '1706.01678#abs', '1706.01678#s17p0', '1706.01678#s16p0', '1706.01678#s3p0', '1706.01678#s0p5', '1706.01678#s7p2', '1706.01678#s0p1', '1706.01678#s0p2', '1706.01678#s15p1', '1706.01678#s5p4', '1706.01678#s0p6', '1706.01678#s0p0', '1706.01678#s15p2', '1706.01678#s11p1']`

### 2. `d01c51155e4719bf587d114bcd403b273c77246f` — **wrong_distractor** (Truy hồi nhầm tài liệu nhiễu (không có tài liệu vàng))
- **Câu hỏi**: What datasets are used for evaluation?
- **Đáp án chuẩn**: `['United Nations Parallel Corpus, IIT Bombay corpus, OpenSubtitles 2018']` | **Dự đoán**: `The datasets used are XNLI for the classification task and Universal Dependencies v2.4 for the parsing task.` (F1=0.00)
- **Gold docs**: `['2002.07306#s8p1']` | **Context docs**: `['2002.07306#s8p3', '2002.07306#fig2', '2002.07306#fig6', '2002.07306#fig4', '2002.07306#fig5', '2002.07306#fig1', '2002.07306#s0p4', '2002.07306#s12p0']`

### 3. `fb1227b3681c69f60eb0539e16c5a8cd784177a7` — **constraint_or_hop_omission** (Bỏ sót điều kiện / thiếu bước suy luận (0 < evidence_recall < 1))
- **Câu hỏi**: What features are used to represent the salience and relative authority of entities?
- **Đáp án chuẩn**: `['Salience features positional features, occurrence frequency and the internal POS structure of the entity and the sentence it occurs in.\nThe relative authority of entity features:   comparative relevance of the news article to the different entities occurring in it.', 'positional features, occurrence frequency, internal POS structure of the entity and the sentence it occurs in, relative entity frequency, centrality measures like PageRank ']` | **Dự đoán**: `Salience is identified by determining if an entity is a central concept in an article, while relative authority is represented by comparing an entity's *a priori* authority (measured via corpus frequency or centrality measures like PageRank) against the authority of its co-occurring entities.` (F1=0.31)
- **Gold docs**: `['1703.10344#s5p5', '1703.10344#s5p6', '1703.10344#s5p9']` | **Context docs**: `['1703.10344#s5p1', '1703.10344#s5p9', '1703.10344#s5p10', '1703.10344#s5p3', '1703.10344#s5p13', '1703.10344#s0p4', '1703.10344#s1p5', '1703.10344#s5p12', '1703.10344#s5p8', '1703.10344#s5p11']`

### 4. `37f8c034a14c7b4d0ab2e0ed1b827cc0eaa71ac6` — **wrong_distractor** (Truy hồi nhầm tài liệu nhiễu (không có tài liệu vàng))
- **Câu hỏi**: What metrics are used for evaluation?
- **Đáp án chuẩn**: `['translation probabilities, Labeled Attachment Scores (LAS)', 'accuracy, Labeled Attachment Scores (LAS)']` | **Dự đoán**: `The metrics used for evaluation are LAS (Labeled Attachment Score) and UAS (Unlabeled Attachment Score) for dependency parsing, and accuracy for natural language inference.` (F1=0.29)
- **Gold docs**: `['2002.07306#s10p0', '2002.07306#s13p0', '2002.07306#s14p0']` | **Context docs**: `['2002.07306#fig2', '2002.07306#fig6', '2002.07306#fig5', '2002.07306#fig4', '2002.07306#s11p1', '2002.07306#s0p4', '2002.07306#fig1', '2002.07306#s8p3', '2002.07306#s12p0', '2002.07306#s11p0']`

### 5. `a1dac888f63c9efaf159d9bdfde7c938636f07b1` — **constraint_or_hop_omission** (Bỏ sót điều kiện / thiếu bước suy luận (0 < evidence_recall < 1))
- **Câu hỏi**: what dataset is used in this paper?
- **Đáp án chuẩn**: `[' the same datasets as BIBREF7', 'same datasets as BIBREF7']` | **Dự đoán**: `The paper uses the Natura 2000 dataset for species distribution prediction and the ScenicOrNot crowdsourced dataset for landscape beauty prediction.` (F1=0.00)
- **Gold docs**: `['1810.12091#s6p0', '1810.12091#s7p1', '1810.12091#s7p6']` | **Context docs**: `['1810.12091#s10p1', '1810.12091#s0p2', '1810.12091#s0p3', '1810.12091#s10p2', '1810.12091#fig2', '1810.12091#s7p6', '1810.12091#s7p1', '1810.12091#s5p4', '1810.12091#s0p4', '1810.12091#s2p3', '1810.12091#fig1', '1810.12091#s7p0', '1810.12091#fig0', '1810.12091#s3p0', '1810.12091#s11p0', '1810.12091#s12p0', '1810.12091#abs', '1810.12091#s7p4']`

### 6. `cc608df2884e1e82679f663ed9d9d67a4b6c03f3` — **wrong_distractor** (Truy hồi nhầm tài liệu nhiễu (không có tài liệu vàng))
- **Câu hỏi**: What evaluation metrics did look at?
- **Đáp án chuẩn**: `['precision, recall, F1 and accuracy', 'Response time, resource consumption (memory, CPU, network bandwidth), precision, recall, F1, accuracy.']` | **Dự đoán**: `unknown` (F1=0.00)
- **Gold docs**: `['1705.01214#fig15', '1705.01214#s14p0']` | **Context docs**: `['1705.01214#s2p1', '1705.01214#s12p27', '1705.01214#s12p72', '1705.01214#s8p14', '1705.01214#s12p71', '1705.01214#s12p41', '1705.01214#s12p17', '1705.01214#s12p29', '1705.01214#s12p15', '1705.01214#s12p18', '1705.01214#s8p11', '1705.01214#s12p61', '1705.01214#s12p31', '1705.01214#s12p14', '1705.01214#s12p26', '1705.01214#s12p13', '1705.01214#s12p2', '1705.01214#s8p10', '1705.01214#s12p11', '1705.01214#s12p9', '1705.01214#s9p8', '1705.01214#s12p8', '1705.01214#s12p21', '1705.01214#s12p12', '1705.01214#s12p7', '1705.01214#s12p16', '1705.01214#s4p25', '1705.01214#s12p10', '1705.01214#s12p20', '1705.01214#s12p22', '1705.01214#s8p12', '1705.01214#s4p24', '1705.01214#s12p57', '1705.01214#s12p19', '1705.01214#s12p23', '1705.01214#s2p0', '1705.01214#s1p7', '1705.01214#s0p6', '1705.01214#s4p15', '1705.01214#s3p12', '1705.01214#s4p22', '1705.01214#s3p4']`

### 7. `9b4dc790e4ff49562992aae4fad3a38621fadd8b` — **generation_or_hallucination** (Truy hồi đủ bằng chứng (evidence_all = 1) nhưng LLM trả lời sai / ảo giác)
- **Câu hỏi**: what are the existing approaches?
- **Đáp án chuẩn**: `['BOW-Tags, BOW-KL(Tags), BOW-All, GloVe']` | **Dự đoán**: `Existing approaches include using principal component analysis and stacked autoencoders (BIBREF31), combining geographic coordinates with word embeddings (BIBREF32), and using word embedding models like Skip-gram to learn POI representations (BIBREF33, BIBREF34, BIBREF35).` (F1=0.00)
- **Gold docs**: `['1810.12091#s9p0']` | **Context docs**: `['1810.12091#s9p0', '1810.12091#s5p6', '1810.12091#s10p0', '1810.12091#s2p2', '1810.12091#s2p0', '1810.12091#s2p1', '1810.12091#s7p0', '1810.12091#s3p0', '1810.12091#s2p3', '1810.12091#abs', '1810.12091#s7p4', '1810.12091#s0p4', '1810.12091#s10p1', '1810.12091#s12p0', '1810.12091#s11p0', '1810.12091#fig0', '1810.12091#fig1', '1810.12091#s1p0', '1810.12091#s0p3', '1810.12091#s1p2', '1810.12091#s8p0', '1810.12091#s5p3', '1810.12091#s5p2', '1810.12091#s5p8', '1810.12091#s1p1', '1810.12091#s4p1', '1810.12091#s5p7', '1810.12091#s10p2', '1810.12091#fig2', '1810.12091#s0p2']`

### 8. `dd76130ec5fac477123fe8880472d03fbafddef6` — **constraint_or_hop_omission** (Bỏ sót điều kiện / thiếu bước suy luận (0 < evidence_recall < 1))
- **Câu hỏi**: What is the state of the art described in the paper?
- **Đáp án chuẩn**: `['ELIZA,  PARRY, A.L.I.C.E., Cleverbot']` | **Dự đoán**: `The state of the art is discussed across three perspectives: types of interactions, types of architecture, and types of context reasoning.` (F1=0.00)
- **Gold docs**: `['1705.01214#s2p0', '1705.01214#s2p1', '1705.01214#s2p2', '1705.01214#s2p3', '1705.01214#s2p4']` | **Context docs**: `['1705.01214#s1p7', '1705.01214#s2p0', '1705.01214#s0p6', '1705.01214#s4p15', '1705.01214#s4p22', '1705.01214#s3p4', '1705.01214#s3p12', '1705.01214#s4p10', '1705.01214#s4p17', '1705.01214#s4p12', '1705.01214#s4p1', '1705.01214#s6p24', '1705.01214#s4p18', '1705.01214#s6p23', '1705.01214#s4p14', '1705.01214#s4p0', '1705.01214#s4p4', '1705.01214#s6p25', '1705.01214#s6p1', '1705.01214#s4p8', '1705.01214#s4p21', '1705.01214#s6p19', '1705.01214#s6p26', '1705.01214#s4p16', '1705.01214#s4p20', '1705.01214#s6p2', '1705.01214#s6p5', '1705.01214#s6p17', '1705.01214#s6p18', '1705.01214#s6p4', '1705.01214#s6p3', '1705.01214#fig18', '1705.01214#fig17', '1705.01214#fig8']`

### 9. `77c34f1033702278f7f044806c1eba0c6ecb8b04` — **constraint_or_hop_omission** (Bỏ sót điều kiện / thiếu bước suy luận (0 < evidence_recall < 1))
- **Câu hỏi**: Do they report results only on English data?
- **Đáp án chuẩn**: `['yes']` | **Dự đoán**: `Yes, the context specifies that the evaluation involves English Wikipedia pages.` (F1=0.00)
- **Gold docs**: `['1703.10344#fig0', '1703.10344#fig1', '1703.10344#s0p1', '1703.10344#s0p6', '1703.10344#s8p0', '1703.10344#s8p1', '1703.10344#s8p2']` | **Context docs**: `['1703.10344#s8p0', '1703.10344#s1p0', '1703.10344#s7p4', '1703.10344#s0p3', '1703.10344#s0p4', '1703.10344#s0p1', '1703.10344#s12p1', '1703.10344#s7p1', '1703.10344#abs', '1703.10344#s1p4', '1703.10344#s0p6', '1703.10344#s5p26', '1703.10344#s5p25', '1703.10344#s5p23', '1703.10344#s11p5', '1703.10344#s11p7', '1703.10344#s5p17', '1703.10344#s5p15', '1703.10344#s5p6', '1703.10344#s5p4', '1703.10344#s5p7', '1703.10344#s5p14', '1703.10344#s5p1', '1703.10344#s5p2', '1703.10344#s11p3', '1703.10344#s1p2', '1703.10344#s0p0', '1703.10344#s8p2', '1703.10344#s7p3', '1703.10344#s8p3', '1703.10344#s12p0', '1703.10344#s9p0', '1703.10344#s1p1', '1703.10344#s8p1', '1703.10344#s5p8', '1703.10344#s1p3', '1703.10344#s1p5', '1703.10344#s6p13', '1703.10344#s11p0', '1703.10344#s5p13', '1703.10344#s2p1', '1703.10344#s5p0', '1703.10344#s5p9', '1703.10344#s6p0', '1703.10344#s8p4', '1703.10344#s3p4', '1703.10344#s0p2', '1703.10344#s6p10', '1703.10344#s7p2', '1703.10344#s0p5', '1703.10344#s7p0', '1703.10344#s2p0', '1703.10344#s5p12', '1703.10344#s5p21', '1703.10344#s3p3', '1703.10344#s5p11', '1703.10344#s7p5', '1703.10344#s2p2', '1703.10344#s5p3', '1703.10344#s5p10', '1703.10344#s3p5', '1703.10344#s3p0', '1703.10344#s3p6']`

### 10. `a9337636b52de375c852682a2561af2c1db5ec63` — **wrong_distractor** (Truy hồi nhầm tài liệu nhiễu (không có tài liệu vàng))
- **Câu hỏi**: Do they employ their indexing-based method to create a sample of a QA Wikipedia dataset?
- **Đáp án chuẩn**: `['yes', 'no']` | **Dự đoán**: `Yes, they use an indexing-based method to create a silver-standard answer retrieval dataset from the entire Wikipedia.` (F1=0.00)
- **Gold docs**: `['1801.02073#s3p2']` | **Context docs**: `['1801.02073#s0p1', '1801.02073#s3p0', '1801.02073#s0p2', '1801.02073#s4p0', '1801.02073#s1p1', '1801.02073#s0p0', '1801.02073#s1p2', '1801.02073#s1p4', '1801.02073#s1p3', '1801.02073#abs', '1801.02073#s1p0', '1801.02073#s2p3', '1801.02073#fig4', '1801.02073#s6p0']`

### 11. `3ddff6b707767c3dd54d7104fe88b628765cae58` — **wrong_distractor** (Truy hồi nhầm tài liệu nhiễu (không có tài liệu vàng))
- **Câu hỏi**: which datasets did they experiment with?
- **Đáp án chuẩn**: `['Universal Dependencies v1.2 treebanks for the following 16 languages: Bulgarian, Croatian, Czech, Danish, English, French, German,\nIndonesian, Italian, Norwegian, Persian, Polish, Portuguese, Slovenian, Spanish, and Swedish', 'Universal Dependencies v1.2 treebanks BIBREF21 , hereafter UD1.2']` | **Dự đoán**: `The study experimented with datasets covering 16 languages, including Czech, French, Italian, and Indonesian.` (F1=0.37)
- **Gold docs**: `['1606.03676#s2p0', '1606.03676#s2p1']` | **Context docs**: `['1606.03676#abs', '1606.03676#s5p0', '1606.03676#s4p0', '1606.03676#s6p1', '1606.03676#s6p2', '1606.03676#s1p3', '1606.03676#s1p2', '1606.03676#s4p1', '1606.03676#s5p1', '1606.03676#s6p0', '1606.03676#fig3', '1606.03676#fig2', '1606.03676#s5p2']`

### 12. `d571e0b0f402a3d36fb30d70cdcd2911df883bc7` — **generation_or_hallucination** (Truy hồi đủ bằng chứng (evidence_all = 1) nhưng LLM trả lời sai / ảo giác)
- **Câu hỏi**: Is the system tested on low-resource languages?
- **Đáp án chuẩn**: `['yes']` | **Dự đoán**: `Yes, the paper addresses transferring pre-trained models to foreign languages, which enables zero-shot transfer to low-resource languages.` (F1=0.00)
- **Gold docs**: `['2002.07306#s8p0']` | **Context docs**: `['2002.07306#abs', '2002.07306#s19p0', '2002.07306#s7p0', '2002.07306#s8p0', '2002.07306#s13p3', '2002.07306#s8p2', '2002.07306#s0p3', '2002.07306#s16p0', '2002.07306#s0p1', '2002.07306#s14p0', '2002.07306#s0p5', '2002.07306#s0p4', '2002.07306#fig1', '2002.07306#s8p3', '2002.07306#s12p0', '2002.07306#s11p0', '2002.07306#s11p2', '2002.07306#s11p1']`

### 13. `2275b0e195cd9cb25f50c5c570da97a4cce5dca8` — **generation_or_hallucination** (Truy hồi đủ bằng chứng (evidence_all = 1) nhưng LLM trả lời sai / ảo giác)
- **Câu hỏi**: How is the model transferred to other languages?
- **Đáp án chuẩn**: `['Build a bilingual language model,   learn the target language specific parameters starting from a pretrained English LM , fine-tune both English and target model to obtain the bilingual LM.']` | **Dự đoán**: `The model is transferred by initializing target language word embeddings within the English embedding space, keeping the encoder layers of the pre-trained English model fixed, and then fine-tuning both the English and target models to create a bilingual language model.` (F1=0.45)
- **Gold docs**: `['2002.07306#s0p2']` | **Context docs**: `['2002.07306#abs', '2002.07306#s0p2', '2002.07306#s19p0', '2002.07306#s6p0', '2002.07306#fig0', '2002.07306#s1p2', '2002.07306#s18p0', '2002.07306#s1p0', '2002.07306#s2p0', '2002.07306#s5p0', '2002.07306#s1p1', '2002.07306#s10p0', '2002.07306#s2p1', '2002.07306#s4p0', '2002.07306#s10p2', '2002.07306#s8p1', '2002.07306#s3p0', '2002.07306#s3p1', '2002.07306#s10p3', '2002.07306#s10p1']`

### 14. `30e21f5bc1d2f80f422c56d62abca9cd3f2cd4a1` — **wrong_distractor** (Truy hồi nhầm tài liệu nhiễu (không có tài liệu vàng))
- **Câu hỏi**: How do they analyze contextual similaries across datasets?
- **Đáp án chuẩn**: `['They compare the tasks that the datasets are suitable for, average number of answer candidates per question, number of token types, average answer candidate lengths, average question lengths, question-answer word overlap.']` | **Dự đoán**: `They perform an intrinsic analysis regarding contextual similarities, question types, and automatically classified answer categories.` (F1=0.19)
- **Gold docs**: `['1801.02073#s2p0', '1801.02073#s2p1']` | **Context docs**: `['1801.02073#s7p0', '1801.02073#s6p0', '1801.02073#s0p2', '1801.02073#s3p0', '1801.02073#s0p1', '1801.02073#s4p0', '1801.02073#abs', '1801.02073#s2p3', '1801.02073#s1p0', '1801.02073#fig4']`

### 15. `1f07e837574519f2b696f3d6fa3230af0b931e5d` — **generation_or_hallucination** (Truy hồi đủ bằng chứng (evidence_all = 1) nhưng LLM trả lời sai / ảo giác)
- **Câu hỏi**: Did they only experiment with one language pair?
- **Đáp án chuẩn**: `['yes']` | **Dự đoán**: `Yes, the system described is a Chinese-to-English SMT system.` (F1=0.00)
- **Gold docs**: `['1608.01084#s9p0']` | **Context docs**: `['1608.01084#s9p2', '1608.01084#s9p0', '1608.01084#s9p3', '1608.01084#s9p1', '1608.01084#s9p5', '1608.01084#s0p0', '1608.01084#s3p6', '1608.01084#s3p3', '1608.01084#s8p2', '1608.01084#s7p4', '1608.01084#s3p5', '1608.01084#s11p0', '1608.01084#s7p8', '1608.01084#fig1', '1608.01084#s8p1', '1608.01084#s7p6', '1608.01084#s3p4', '1608.01084#s8p3']`

### 16. `d9b6c61fc6d29ad399d27b931b6cb7b1117b314a` — **wrong_distractor** (Truy hồi nhầm tài liệu nhiễu (không có tài liệu vàng))
- **Câu hỏi**: Where is a question generation model used?
- **Đáp án chuẩn**: `['The question generation model provides each candidate answer with a score by measuring semantic relevance between the question and the generated question based on the semantics of the candidate answer. ', 'framework consisting of both a question answering model and a question generation model']` | **Dự đoán**: `It is used in the Knowledge Based Machine Reading Comprehension framework to associate natural language phrases with knowledge-based representations.` (F1=0.10)
- **Gold docs**: `['1809.04267#s0p3']` | **Context docs**: `['1809.04267#s7p0', '1809.04267#s8p0', '1809.04267#s2p2', '1809.04267#s8p1', '1809.04267#s2p0', '1809.04267#s15p1', '1809.04267#s15p0', '1809.04267#s9p0', '1809.04267#s4p1', '1809.04267#s9p1']`

### 17. `b65a83a24fc66728451bb063cf6ec50134c8bfb0` — **generation_or_hallucination** (Truy hồi đủ bằng chứng (evidence_all = 1) nhưng LLM trả lời sai / ảo giác)
- **Câu hỏi**: How are sentences selected from the summary graph?
- **Đáp án chuẩn**: `[' finding the important sentences from the story, extracting the key information from those sentences using their AMR graphs', ' Two methods: first is to simply pick initial few sentences,  second is to capture the relation between the two most important entities  (select the first sentence which contains both these entities).']` | **Dự đoán**: `unknown` (F1=0.00)
- **Gold docs**: `['1706.01678#s5p0', '1706.01678#s5p6']` | **Context docs**: `['1706.01678#s0p5', '1706.01678#s5p0', '1706.01678#s5p6', '1706.01678#s5p3', '1706.01678#s5p8', '1706.01678#s5p1', '1706.01678#s5p7', '1706.01678#s5p2', '1706.01678#s16p0', '1706.01678#s3p0', '1706.01678#abs', '1706.01678#s8p2', '1706.01678#s7p2', '1706.01678#s0p7', '1706.01678#s17p0', '1706.01678#s7p0']`

### 18. `a6a48de63c1928238b37c2a01c924b852fe752f8` — **constraint_or_hop_omission** (Bỏ sót điều kiện / thiếu bước suy luận (0 < evidence_recall < 1))
- **Câu hỏi**: Which other methods do they compare with?
- **Đáp án chuẩn**: `['Lead-3, Lead-1-AMR', 'Lead-3 model,  Lead-1-AMR, BIBREF0 ']` | **Dự đoán**: `They compare their method with Lead-1 and the method used in BIBREF0.` (F1=0.13)
- **Gold docs**: `['1706.01678#s7p1', '1706.01678#s7p4', '1706.01678#s8p3']` | **Context docs**: `['1706.01678#s8p0', '1706.01678#s16p0', '1706.01678#s8p2', '1706.01678#s17p0', '1706.01678#s7p0', '1706.01678#abs', '1706.01678#s0p7', '1706.01678#s3p0', '1706.01678#s7p2', '1706.01678#s0p5', '1706.01678#s11p2', '1706.01678#s8p3', '1706.01678#s8p4', '1706.01678#s11p1', '1706.01678#s11p0', '1706.01678#s11p3', '1706.01678#s15p0', '1706.01678#s12p0']`

### 19. `c7b6e6cb997de1660fd24d31759fe6bb21c7863f` — **generation_or_hallucination** (Truy hồi đủ bằng chứng (evidence_all = 1) nhưng LLM trả lời sai / ảo giác)
- **Câu hỏi**: How many electrodes were used on the subject in EEG sessions?
- **Đáp án chuẩn**: `['1913 signals']` | **Dự đoán**: `unknown` (F1=0.00)
- **Gold docs**: `['1904.04358#s8p0']` | **Context docs**: `['1904.04358#s3p0', '1904.04358#s8p0', '1904.04358#abs', '1904.04358#s9p3', '1904.04358#s8p1', '1904.04358#s0p1', '1904.04358#s2p0', '1904.04358#s0p0']`

### 20. `deb89bca0925657e0f91ab5daca78b9e548de2bd` — **wrong_distractor** (Truy hồi nhầm tài liệu nhiễu (không có tài liệu vàng))
- **Câu hỏi**: What are the five different binary classification tasks?
- **Đáp án chuẩn**: `[' presence/absence of consonants, phonemic nasal, bilabial, high-front vowels and high-back vowels.', 'presence/absence of consonants, presence/absence of phonemic nasal, presence/absence of bilabial, presence/absence of high-front vowels, and presence/absence of high-back vowels']` | **Dự đoán**: `unknown` (F1=0.00)
- **Gold docs**: `['1904.04358#s7p0']` | **Context docs**: `['1904.04358#s10p0', '1904.04358#s9p2', '1904.04358#fig0', '1904.04358#fig2', '1904.04358#fig5', '1904.04358#fig1', '1904.04358#fig4', '1904.04358#s11p0', '1904.04358#fig3', '1904.04358#abs', '1904.04358#s6p0', '1904.04358#s1p0', '1904.04358#s5p1']`
