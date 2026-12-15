# Phân tích lỗi — `repro_sgrag_erqa`

## Phân bố các loại lỗi theo phương pháp

| method | n_total | n_wrong | missing_evidence | constraint_or_hop_omission | wrong_distractor | generation_or_hallucination |
|---|---|---|---|---|---|---|
| sgrag | 300 | 35 | 0 (0.0%) | 0 (0.0%) | 14 (40.0%) | 21 (60.0%) |

## Phương pháp: `sgrag` (35/300 câu F1 < 0.5)

### 1. `erqa-0089` — **generation_or_hallucination** (Truy hồi đủ bằng chứng (evidence_all = 1) nhưng LLM trả lời sai / ảo giác)
- **Câu hỏi**: Which composer has won the BFCA Critics' Choice Award for Best Composer and was nominated for their work on "Catch Me If You Can," while also being associated with adventure films from the United States?
- **Đáp án chuẩn**: `['Harry Potter and the Chamber of Secrets']` | **Dự đoán**: `unknown` (F1=0.00)
- **Gold docs**: `['subgraphs_batch_001_textual_subgraph_0272.graphml']` | **Context docs**: `['subgraphs_batch_001_textual_subgraph_0272.graphml', 'subgraphs_batch_002_textual_subgraph_0805.graphml', 'subgraphs_batch_002_textual_subgraph_0861.graphml', 'subgraphs_batch_002_textual_subgraph_0931.graphml', 'subgraphs_batch_002_textual_subgraph_0154.graphml', 'subgraphs_batch_002_textual_subgraph_0119.graphml']`

### 2. `erqa-0039` — **generation_or_hallucination** (Truy hồi đủ bằng chứng (evidence_all = 1) nhưng LLM trả lời sai / ảo giác)
- **Câu hỏi**: Which comedy film released on DVD was made in the UK, primarily in English, and has an official website?
- **Đáp án chuẩn**: `['Evan Almighty']` | **Dự đoán**: `unknown` (F1=0.00)
- **Gold docs**: `['subgraphs_batch_001_textual_subgraph_0730.graphml']` | **Context docs**: `['subgraphs_batch_002_textual_subgraph_0164.graphml', 'subgraphs_batch_002_textual_subgraph_0291.graphml', 'subgraphs_batch_001_textual_subgraph_0582.graphml', 'subgraphs_batch_001_textual_subgraph_0730.graphml', 'subgraphs_batch_001_textual_subgraph_0965.graphml']`

### 3. `erqa-0212` — **generation_or_hallucination** (Truy hồi đủ bằng chứng (evidence_all = 1) nhưng LLM trả lời sai / ảo giác)
- **Câu hỏi**: Who is the person that has connections to both Seattle and Palm Beach, and has been linked to Haim Saban and Johnny Yong Bosch in a personal union?
- **Đáp án chuẩn**: `['Marriage']` | **Dự đoán**: `unknown` (F1=0.00)
- **Gold docs**: `['subgraphs_batch_001_textual_subgraph_0230.graphml']` | **Context docs**: `['subgraphs_batch_001_textual_subgraph_0230.graphml', 'subgraphs_batch_002_textual_subgraph_0807.graphml', 'subgraphs_batch_002_textual_subgraph_0573.graphml', 'subgraphs_batch_001_textual_subgraph_0282.graphml', 'subgraphs_batch_001_textual_subgraph_0558.graphml']`

### 4. `erqa-0174` — **generation_or_hallucination** (Truy hồi đủ bằng chứng (evidence_all = 1) nhưng LLM trả lời sai / ảo giác)
- **Câu hỏi**: Which event involved a participant from Costa Rica who excelled in both rowing and shooting sports, ultimately securing a gold medal?
- **Đáp án chuẩn**: `['1936 Summer Olympics']` | **Dự đoán**: `unknown` (F1=0.00)
- **Gold docs**: `['subgraphs_batch_001_textual_subgraph_0041.graphml']` | **Context docs**: `['subgraphs_batch_001_textual_subgraph_0041.graphml', 'subgraphs_batch_001_textual_subgraph_0065.graphml', 'subgraphs_batch_001_textual_subgraph_0046.graphml', 'subgraphs_batch_001_textual_subgraph_0043.graphml', 'subgraphs_batch_001_textual_subgraph_0113.graphml', 'subgraphs_batch_001_textual_subgraph_0148.graphml']`

### 5. `erqa-0296` — **wrong_distractor** (Truy hồi nhầm tài liệu nhiễu (không có tài liệu vàng))
- **Câu hỏi**: Which comedy film, made in the United States and primarily in English, had an estimated budget denominated in United States Dollars?
- **Đáp án chuẩn**: `['Star Trek IV: The Voyage Home']` | **Dự đoán**: `The Simpsons Movie` (F1=0.00)
- **Gold docs**: `['subgraphs_batch_001_textual_subgraph_0474.graphml']` | **Context docs**: `['subgraphs_batch_002_textual_subgraph_0154.graphml', 'subgraphs_batch_001_textual_subgraph_0271.graphml', 'subgraphs_batch_001_textual_subgraph_0299.graphml', 'subgraphs_batch_001_textual_subgraph_0582.graphml', 'subgraphs_batch_002_textual_subgraph_0325.graphml']`

### 6. `erqa-0061` — **wrong_distractor** (Truy hồi nhầm tài liệu nhiễu (không có tài liệu vàng))
- **Câu hỏi**: What film was released in the United States, has an estimated budget in United States Dollars, and is primarily in the English language?
- **Đáp án chuẩn**: `['Night at the Museum']` | **Dự đoán**: `The Simpsons Movie, Shrek, True Grit, or Van Helsing` (F1=0.00)
- **Gold docs**: `['subgraphs_batch_001_textual_subgraph_0350.graphml']` | **Context docs**: `['subgraphs_batch_002_textual_subgraph_0154.graphml', 'subgraphs_batch_001_textual_subgraph_0271.graphml', 'subgraphs_batch_001_textual_subgraph_0299.graphml', 'subgraphs_batch_001_textual_subgraph_0582.graphml', 'subgraphs_batch_002_textual_subgraph_0325.graphml']`

### 7. `erqa-0245` — **wrong_distractor** (Truy hồi nhầm tài liệu nhiễu (không có tài liệu vàng))
- **Câu hỏi**: Which film, known for its political drama and war themes, is associated with an official website and has a strong connection to the United States of America?
- **Đáp án chuẩn**: `['Hotel Rwanda']` | **Dự đoán**: `John Adams` (F1=0.00)
- **Gold docs**: `['subgraphs_batch_002_textual_subgraph_0100.graphml']` | **Context docs**: `['subgraphs_batch_002_textual_subgraph_0164.graphml', 'subgraphs_batch_002_textual_subgraph_0950.graphml', 'subgraphs_batch_002_textual_subgraph_0642.graphml', 'subgraphs_batch_002_textual_subgraph_0990.graphml', 'subgraphs_batch_002_textual_subgraph_0093.graphml', 'subgraphs_batch_002_textual_subgraph_0939.graphml', 'subgraphs_batch_002_textual_subgraph_0136.graphml', 'subgraphs_batch_002_textual_subgraph_0970.graphml', 'subgraphs_batch_002_textual_subgraph_0291.graphml']`

### 8. `erqa-0060` — **generation_or_hallucination** (Truy hồi đủ bằng chứng (evidence_all = 1) nhưng LLM trả lời sai / ảo giác)
- **Câu hỏi**: Who is the screenwriter for Saturday Night Live, also known for being an actor from Great Britain and a television director?
- **Đáp án chuẩn**: `['Adam McKay']` | **Dự đoán**: `unknown` (F1=0.00)
- **Gold docs**: `['subgraphs_batch_002_textual_subgraph_0104.graphml']` | **Context docs**: `['subgraphs_batch_002_textual_subgraph_0104.graphml', 'subgraphs_batch_002_textual_subgraph_0770.graphml', 'subgraphs_batch_001_textual_subgraph_0763.graphml', 'subgraphs_batch_002_textual_subgraph_0095.graphml', 'subgraphs_batch_001_textual_subgraph_0944.graphml', 'subgraphs_batch_002_textual_subgraph_0929.graphml']`

### 9. `erqa-0220` — **generation_or_hallucination** (Truy hồi đủ bằng chứng (evidence_all = 1) nhưng LLM trả lời sai / ảo giác)
- **Câu hỏi**: Who is the artist born in Chicago, known for being a record producer from Great Britain, fluent in English, and of United States nationality?
- **Đáp án chuẩn**: `['Richard Marx']` | **Dự đoán**: `unknown` (F1=0.00)
- **Gold docs**: `['subgraphs_batch_002_textual_subgraph_0421.graphml']` | **Context docs**: `['subgraphs_batch_002_textual_subgraph_0970.graphml', 'subgraphs_batch_002_textual_subgraph_0845.graphml', 'subgraphs_batch_002_textual_subgraph_0962.graphml', 'subgraphs_batch_002_textual_subgraph_0421.graphml', 'subgraphs_batch_002_textual_subgraph_0605.graphml', 'subgraphs_batch_001_textual_subgraph_0102.graphml', 'subgraphs_batch_002_textual_subgraph_0947.graphml']`

### 10. `erqa-0272` — **wrong_distractor** (Truy hồi nhầm tài liệu nhiễu (không có tài liệu vàng))
- **Câu hỏi**: Which institution, known for its white colors and located in the United States, is affiliated with an official website and offers education at Middlebury College?
- **Đáp án chuẩn**: `['Middlebury College']` | **Dự đoán**: `unknown` (F1=0.00)
- **Gold docs**: `['subgraphs_batch_002_textual_subgraph_0652.graphml']` | **Context docs**: `['subgraphs_batch_002_textual_subgraph_0151.graphml', 'subgraphs_batch_002_textual_subgraph_0144.graphml', 'subgraphs_batch_001_textual_subgraph_0828.graphml', 'subgraphs_batch_001_textual_subgraph_0663.graphml', 'subgraphs_batch_001_textual_subgraph_0532.graphml']`

### 11. `erqa-0287` — **wrong_distractor** (Truy hồi nhầm tài liệu nhiễu (không có tài liệu vàng))
- **Câu hỏi**: Which institution is known for its campuses where students often graduate with degrees in History and English Language, and also has an official website?
- **Đáp án chuẩn**: `['Colgate University']` | **Dự đoán**: `University of Delaware` (F1=0.40)
- **Gold docs**: `['subgraphs_batch_002_textual_subgraph_0497.graphml']` | **Context docs**: `['subgraphs_batch_001_textual_subgraph_0828.graphml', 'subgraphs_batch_001_textual_subgraph_0663.graphml', 'subgraphs_batch_001_textual_subgraph_0532.graphml', 'subgraphs_batch_002_textual_subgraph_0775.graphml', 'subgraphs_batch_002_textual_subgraph_0466.graphml']`

### 12. `erqa-0047` — **generation_or_hallucination** (Truy hồi đủ bằng chứng (evidence_all = 1) nhưng LLM trả lời sai / ảo giác)
- **Câu hỏi**: Who is the female actor from Great Britain who has won a Screen Actors Guild Award for Outstanding Performance by an Ensemble in a Drama Series, and has also been nominated for the same award alongside Paul Guilfoyle?
- **Đáp án chuẩn**: `['Marg Helgenberger']` | **Dự đoán**: `unknown` (F1=0.00)
- **Gold docs**: `['subgraphs_batch_001_textual_subgraph_0852.graphml']` | **Context docs**: `['subgraphs_batch_001_textual_subgraph_0852.graphml', 'subgraphs_batch_002_textual_subgraph_0173.graphml', 'subgraphs_batch_002_textual_subgraph_0876.graphml', 'subgraphs_batch_001_textual_subgraph_0763.graphml', 'subgraphs_batch_002_textual_subgraph_0318.graphml']`

### 13. `erqa-0213` — **wrong_distractor** (Truy hồi nhầm tài liệu nhiễu (không có tài liệu vàng))
- **Câu hỏi**: [API调用失败] Error code: 400, with error text {"contentFilter":[{"level":1,"role":"assistant"}],"error":{"code":"1301","message":"系统检测到输入或生成内容可能包含不安全或敏感内容，请您避免输入易产生敏感内容的提示语，感谢您的配合。"}}
- **Đáp án chuẩn**: `['Basketball']` | **Dự đoán**: `unknown` (F1=0.00)
- **Gold docs**: `['subgraphs_batch_001_textual_subgraph_0180.graphml']` | **Context docs**: `['subgraphs_batch_001_textual_subgraph_0555.graphml', 'subgraphs_batch_002_textual_subgraph_0306.graphml', 'subgraphs_batch_001_textual_subgraph_0966.graphml', 'subgraphs_batch_002_textual_subgraph_0574.graphml', 'subgraphs_batch_002_textual_subgraph_0844.graphml', 'subgraphs_batch_002_textual_subgraph_0917.graphml', 'subgraphs_batch_002_textual_subgraph_0922.graphml', 'subgraphs_batch_002_textual_subgraph_0931.graphml', 'subgraphs_batch_002_textual_subgraph_0196.graphml']`

### 14. `erqa-0167` — **generation_or_hallucination** (Truy hồi đủ bằng chứng (evidence_all = 1) nhưng LLM trả lời sai / ảo giác)
- **Câu hỏi**: Which Olympic sport is associated with athletes from Venezuela who participated in the 2000, 2012, and 1984 Summer Olympics?
- **Đáp án chuẩn**: `['Diving']` | **Dự đoán**: `unknown` (F1=0.00)
- **Gold docs**: `['subgraphs_batch_001_textual_subgraph_0010.graphml']` | **Context docs**: `['subgraphs_batch_001_textual_subgraph_0010.graphml', 'subgraphs_batch_001_textual_subgraph_0071.graphml', 'subgraphs_batch_001_textual_subgraph_0073.graphml', 'subgraphs_batch_001_textual_subgraph_0067.graphml', 'subgraphs_batch_001_textual_subgraph_0082.graphml']`

### 15. `erqa-0295` — **generation_or_hallucination** (Truy hồi đủ bằng chứng (evidence_all = 1) nhưng LLM trả lời sai / ảo giác)
- **Câu hỏi**: Which adventure film, featuring a visual effects supervisor and originating from the United States with English as its language, is this hidden entity related to?
- **Đáp án chuẩn**: `['Tin Man']` | **Dự đoán**: `Pirates of the Caribbean: On Stranger Tides` (F1=0.00)
- **Gold docs**: `['subgraphs_batch_002_textual_subgraph_0498.graphml']` | **Context docs**: `['subgraphs_batch_001_textual_subgraph_0500.graphml', 'subgraphs_batch_001_textual_subgraph_0282.graphml', 'subgraphs_batch_001_textual_subgraph_0299.graphml', 'subgraphs_batch_002_textual_subgraph_0498.graphml', 'subgraphs_batch_001_textual_subgraph_0483.graphml']`

### 16. `erqa-0035` — **generation_or_hallucination** (Truy hồi đủ bằng chứng (evidence_all = 1) nhưng LLM trả lời sai / ảo giác)
- **Câu hỏi**: Which film was released in Australia and the United States, and also has an official website?
- **Đáp án chuẩn**: `['Fight Club']` | **Dự đoán**: `Memento` (F1=0.00)
- **Gold docs**: `['subgraphs_batch_002_textual_subgraph_0164.graphml']` | **Context docs**: `['subgraphs_batch_002_textual_subgraph_0164.graphml', 'subgraphs_batch_001_textual_subgraph_0892.graphml', 'subgraphs_batch_001_textual_subgraph_0763.graphml', 'subgraphs_batch_001_textual_subgraph_0560.graphml', 'subgraphs_batch_002_textual_subgraph_0823.graphml', 'subgraphs_batch_002_textual_subgraph_0074.graphml']`

### 17. `erqa-0255` — **generation_or_hallucination** (Truy hồi đủ bằng chứng (evidence_all = 1) nhưng LLM trả lời sai / ảo giác)
- **Câu hỏi**: Who is the female actor from Great Britain who has been nominated for awards alongside Anthony Edwards and is married to him?
- **Đáp án chuẩn**: `['Kellie Martin']` | **Dự đoán**: `unknown` (F1=0.00)
- **Gold docs**: `['subgraphs_batch_002_textual_subgraph_0589.graphml']` | **Context docs**: `['subgraphs_batch_001_textual_subgraph_0763.graphml', 'subgraphs_batch_002_textual_subgraph_0589.graphml', 'subgraphs_batch_002_textual_subgraph_0658.graphml', 'subgraphs_batch_001_textual_subgraph_0852.graphml', 'subgraphs_batch_001_textual_subgraph_0546.graphml']`

### 18. `erqa-0088` — **wrong_distractor** (Truy hồi nhầm tài liệu nhiễu (không có tài liệu vàng))
- **Câu hỏi**: Which institution, known for its land-grant status and where students often graduate with proficiency in the English language, is affiliated with an official website and located in Bozeman?
- **Đáp án chuẩn**: `['Montana State University - Bozeman']` | **Dự đoán**: `unknown` (F1=0.00)
- **Gold docs**: `['subgraphs_batch_002_textual_subgraph_0466.graphml']` | **Context docs**: `['subgraphs_batch_001_textual_subgraph_0828.graphml', 'subgraphs_batch_001_textual_subgraph_0663.graphml', 'subgraphs_batch_001_textual_subgraph_0532.graphml', 'subgraphs_batch_002_textual_subgraph_0775.graphml', 'subgraphs_batch_002_textual_subgraph_0741.graphml']`

### 19. `erqa-0275` — **wrong_distractor** (Truy hồi nhầm tài liệu nhiễu (không có tài liệu vàng))
- **Câu hỏi**: Which film, featuring a sound mixer and shot in 35 mm format, is affiliated with the United States and has an official website?
- **Đáp án chuẩn**: `['Mamma Mia!']` | **Dự đoán**: `unknown` (F1=0.00)
- **Gold docs**: `['subgraphs_batch_002_textual_subgraph_0025.graphml']` | **Context docs**: `['subgraphs_batch_002_textual_subgraph_0164.graphml', 'subgraphs_batch_002_textual_subgraph_0325.graphml', 'subgraphs_batch_001_textual_subgraph_0895.graphml', 'subgraphs_batch_002_textual_subgraph_0670.graphml', 'subgraphs_batch_001_textual_subgraph_0610.graphml']`

### 20. `erqa-0215` — **generation_or_hallucination** (Truy hồi đủ bằng chứng (evidence_all = 1) nhưng LLM trả lời sai / ảo giác)
- **Câu hỏi**: Which film, known for blending action and adventure genres, was executive produced and had its release dates in the United States?
- **Đáp án chuẩn**: `['Star Trek']` | **Dự đoán**: `unknown` (F1=0.00)
- **Gold docs**: `['subgraphs_batch_001_textual_subgraph_0377.graphml']` | **Context docs**: `['subgraphs_batch_001_textual_subgraph_0282.graphml', 'subgraphs_batch_001_textual_subgraph_0485.graphml', 'subgraphs_batch_001_textual_subgraph_0763.graphml', 'subgraphs_batch_002_textual_subgraph_0164.graphml', 'subgraphs_batch_001_textual_subgraph_0377.graphml']`
