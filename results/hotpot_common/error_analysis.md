# Phân tích lỗi — `hotpot_common`

## Phân bố các loại lỗi theo phương pháp

| method | n_total | n_wrong | missing_evidence | constraint_or_hop_omission | wrong_distractor | generation_or_hallucination |
|---|---|---|---|---|---|---|
| sgrag | 300 | 82 | 0 (0.0%) | 21 (25.6%) | 5 (6.1%) | 56 (68.3%) |

## Phương pháp: `sgrag` (82/300 câu F1 < 0.5)

### 1. `5adc53f75542996e6852530a` — **generation_or_hallucination** (Truy hồi đủ bằng chứng (evidence_all = 1) nhưng LLM trả lời sai / ảo giác)
- **Câu hỏi**: Are both Cypress and Ajuga genera?
- **Đáp án chuẩn**: `['no']` | **Dự đoán**: `Yes` (F1=0.00)
- **Gold docs**: `['Cypress', 'Ajuga']` | **Context docs**: `['Rhabdodontidae', 'Jon Paul Puno', 'Ajuga', 'Cypress', 'Libocedrus', 'Ajugeae', 'Abrus', 'Cupressus', 'Hydrangea', 'Cimicifuga']`

### 2. `5a78d38455429970f5fffd94` — **constraint_or_hop_omission** (Bỏ sót điều kiện / thiếu bước suy luận (0 < evidence_recall < 1))
- **Câu hỏi**: Who is one other client that is represented by the same person that also represents a barrister at Doughty Street Chambers?
- **Đáp án chuẩn**: `['Angelina Jolie']` | **Dự đoán**: `Julian Assange` (F1=0.00)
- **Gold docs**: `['Justin Smith (milliner)', 'Amal Clooney']` | **Context docs**: `['Doughty Street Chambers', '18 Doughty Street', 'Street art', 'Drew Sidora', 'Mónica Feria Tinta', 'Doughty Street', 'Edward Fitzgerald (barrister)', 'Amal Clooney', 'Doreen Ketchens', 'Shahram Taghavi']`

### 3. `5a84cf175542992a431d1aa2` — **generation_or_hallucination** (Truy hồi đủ bằng chứng (evidence_all = 1) nhưng LLM trả lời sai / ảo giác)
- **Câu hỏi**: Which band has more constant members, Lilys or Ratatat?
- **Đáp án chuẩn**: `['Ratatat']` | **Dự đoán**: `Lilys` (F1=0.00)
- **Gold docs**: `['Lilys', 'Ratatat']` | **Context docs**: `['Precollection', 'Lilys', 'Ratatat', 'TLC (group)', 'John Reis', 'Lisa Lopes', 'Obits', 'The Flowers of Romance (band)', 'Highlight (band)', 'Myles Kennedy']`

### 4. `5a75321555429916b0164290` — **constraint_or_hop_omission** (Bỏ sót điều kiện / thiếu bước suy luận (0 < evidence_recall < 1))
- **Câu hỏi**: What is the title of the person who is Head of the Department of Biological Sciences at the University of Lincoln
- **Đáp án chuẩn**: `['Doctor']` | **Dự đoán**: `Professor of Veterinary Behavioural Medicine` (F1=0.00)
- **Gold docs**: `['Daniel Mills (biologist)', 'Doctor of Philosophy']` | **Context docs**: `['Daniel Mills (biologist)', "Valentino's", 'David M. Sever', 'Historical Studies in the Natural Sciences', 'Umesh Varshney', 'William McGinnis', 'Richard W. Aldrich', 'Alan Kamil', 'Steven K. Galson']`

### 5. `5ae7edee554299540e5a56ad` — **generation_or_hallucination** (Truy hồi đủ bằng chứng (evidence_all = 1) nhưng LLM trả lời sai / ảo giác)
- **Câu hỏi**: The Church of the Guanche People was founded in the city that is on the most populated island of what larger area?
- **Đáp án chuẩn**: `['Macaronesia']` | **Dự đoán**: `Canary Islands` (F1=0.00)
- **Gold docs**: `['Church of the Guanche People', 'Tenerife']` | **Context docs**: `['List of Walt Disney Pictures films', 'Lewistown, Pennsylvania', 'Church of the Guanche People', 'Guanche mummies', 'University of Copenhagen', 'Floral Park, New York', 'Tenerife', 'Mactan', 'Wheeling Island', 'Câmara de Lobos', 'Pungdo']`

### 6. `5adfc06d55429906c02daa2a` — **constraint_or_hop_omission** (Bỏ sót điều kiện / thiếu bước suy luận (0 < evidence_recall < 1))
- **Câu hỏi**: What is the name of the largest shipping facility in the Northeastern United States, where the Boston Red Socks play?
- **Đáp án chuẩn**: `['Port of Boston']` | **Dự đoán**: `unknown` (F1=0.00)
- **Gold docs**: `['Congress Street Grounds', 'Boston Harbor']` | **Context docs**: `['Braves Field', 'Ross Winans', 'Lewistown, Pennsylvania', "Disney's Adventures of the Gummi Bears", 'Boston Harbor', 'Greater Boston', 'New Bedford Bay Sox', 'Newark Bay', 'The Sports Museum']`

### 7. `5a8fa2955542992414482b11` — **generation_or_hallucination** (Truy hồi đủ bằng chứng (evidence_all = 1) nhưng LLM trả lời sai / ảo giác)
- **Câu hỏi**: Which film was directed by Wayne Coles-Janess, Tender Fictions or Bougainville – Our Island Our Fight?
- **Đáp án chuẩn**: `['Bougainville']` | **Dự đoán**: `Bougainville – Our Island Our Fight` (F1=0.29)
- **Gold docs**: `['Tender Fictions', 'Bougainville – Our Island Our Fight']` | **Context docs**: `['Bougainville – Our Island Our Fight', 'Life at the End of the Rainbow', 'Tender Fictions', 'The Flapper', 'Cars 3', 'The Coconut Revolution', 'Wayne Coles-Janess', 'Blinding Edge Pictures', 'Remember the Titans', 'Nicolas Cage']`

### 8. `5ade636255429939a52fe896` — **generation_or_hallucination** (Truy hồi đủ bằng chứng (evidence_all = 1) nhưng LLM trả lời sai / ảo giác)
- **Câu hỏi**: Kresy, which roughly was a part of the land beyond the so-called Curson Line, was drawn for what reason?
- **Đáp án chuẩn**: `['demarcation line between the newly emerging states, the Second Polish Republic, and the Soviet Union']` | **Dự đoán**: `as a diplomatic basis for the future border agreement` (F1=0.00)
- **Gold docs**: `['Kresy', 'Curzon Line']` | **Context docs**: `['Kresy', 'Curzon Line', 'New York – New Jersey Line War', 'Lindon (Middle-earth)', 'Front Range', 'Great Falls Tectonic Zone', 'Ewen Cameron Bruce', 'Transoxiana', 'Parallel 36°30′ north']`

### 9. `5ae153915542990adbacf752` — **generation_or_hallucination** (Truy hồi đủ bằng chứng (evidence_all = 1) nhưng LLM trả lời sai / ảo giác)
- **Câu hỏi**: In between Burton C. Bell and Billy Idol who is known professionally as Billy Idol?
- **Đáp án chuẩn**: `['William Michael Albert Broad']` | **Dự đoán**: `unknown` (F1=0.00)
- **Gold docs**: `['Burton C. Bell', 'Billy Idol']` | **Context docs**: `["Devil's Playground (album)", 'The Very Best of Billy Idol: Idolize Yourself', 'Billy Idol (album)', 'White Wedding (song)', 'Cyberpunk (album)', 'Billy Idol', 'Burton C. Bell', 'Greatest Hits (Billy Idol album)', 'Billy Corgan', 'Cradle of Love (Billy Idol song)']`

### 10. `5ac3090d5542990b17b154fc` — **constraint_or_hop_omission** (Bỏ sót điều kiện / thiếu bước suy luận (0 < evidence_recall < 1))
- **Câu hỏi**: Operalia, The World Opera Competition helped launch the career of an operatic soprano of what nationality?
- **Đáp án chuẩn**: `['Bulgarian']` | **Dự đoán**: `American` (F1=0.00)
- **Gold docs**: `['Operalia, The World Opera Competition', 'Sonya Yoncheva']` | **Context docs**: `['Andrea Carroll (soprano)', 'Guanqun Yu', 'Liao Changyong', 'Bogdan Volkov', 'Operalia, The World Opera Competition', 'Czesław Miłosz', 'Maria Katzarava', 'Janet Williams (soprano)', 'Rachel Willis-Sørensen', 'Rita Fornia']`

### 11. `5ab925c755429919ba4e23d6` — **generation_or_hallucination** (Truy hồi đủ bằng chứng (evidence_all = 1) nhưng LLM trả lời sai / ảo giác)
- **Câu hỏi**: J. Searle Dawley and Ken Annakin were both directors of what?
- **Đáp án chuẩn**: `['Kenneth Cooper "Ken" Annakin, OBE (10 August 1914 – 22 April 2009) was a prolific English film director.']` | **Dự đoán**: `films` (F1=0.00)
- **Gold docs**: `['J. Searle Dawley', 'Ken Annakin']` | **Context docs**: `['J. Searle Dawley', 'Ken Annakin', 'On the Broad Stairway', 'The Diamond Crown', 'Ken Kwapis', 'Trio (film)', 'Alan J. Pakula', 'Dan Ouellette', 'Robert Mulligan', "Bab's Diary"]`

### 12. `5a83a7e15542992ef85e2347` — **generation_or_hallucination** (Truy hồi đủ bằng chứng (evidence_all = 1) nhưng LLM trả lời sai / ảo giác)
- **Câu hỏi**: Who voices Homer Simpson's character on the animated television series? 
- **Đáp án chuẩn**: `['Daniel Louis Castellaneta']` | **Dự đoán**: `Dan Castellaneta` (F1=0.40)
- **Gold docs**: `['Homer Simpson', 'Dan Castellaneta']` | **Context docs**: `['Kim Johnston Ulrich', 'Rachelle Henry', 'Volvo 300 Series', 'Homer Simpson', 'Dan Castellaneta', 'Grampa Simpson', 'Mona Simpson (The Simpsons)', 'Homer to the Max', 'Ned Flanders', 'Girly Edition', 'Citizen Joe']`

### 13. `5ae54c085542992663a4f1c4` — **constraint_or_hop_omission** (Bỏ sót điều kiện / thiếu bước suy luận (0 < evidence_recall < 1))
- **Câu hỏi**: What are some other areas that share a common deer species with the forests of Mara and Mondrem?
- **Đáp án chuẩn**: `['New Zealand, Canada, the United States, the Falkland Islands, and Peru.']` | **Dự đoán**: `unknown` (F1=0.00)
- **Gold docs**: `['Forests of Mara and Mondrem', 'Fallow deer']` | **Context docs**: `['Forests of Mara and Mondrem', 'Colocasia', 'Marsh deer', 'Red deer', 'Moose', 'Visayan spotted deer', 'Trans-Baikal conifer forests', 'Indian muntjac']`

### 14. `5abd05e655429965836004f1` — **constraint_or_hop_omission** (Bỏ sót điều kiện / thiếu bước suy luận (0 < evidence_recall < 1))
- **Câu hỏi**: What was the companion piece that Poe's brother published?
- **Đáp án chuẩn**: `['"The Whalestoe Letters"']` | **Dự đoán**: `unknown` (F1=0.00)
- **Gold docs**: `['Haunted (Poe album)', 'House of Leaves']` | **Context docs**: `['Haunted (Poe album)', 'Drew Sidora', 'A Predicament', 'The Picture of Dorian Gray', 'Edward Albee', 'Koi Kaze', 'Pierrot lunaire (book)', 'The Father-Thing (collection)', 'The Bone Forest', 'Imperial Bedrooms']`

### 15. `5a84f06f5542994c784dda92` — **generation_or_hallucination** (Truy hồi đủ bằng chứng (evidence_all = 1) nhưng LLM trả lời sai / ảo giác)
- **Câu hỏi**: What type of community does Bob Hope Airport and Boeing Field have in common?
- **Đáp án chuẩn**: `['public']` | **Dự đoán**: `unknown` (F1=0.00)
- **Gold docs**: `['Bob Hope Airport', 'Boeing Field']` | **Context docs**: `['Eryngium', 'John Wick: Chapter 2', 'Boeing Field', 'Bob Hope Airport', 'Burbank–Bob Hope Airport station', 'Bob Hope School', 'Boeing Plant 2', 'Proposed Chicago south suburban airport', "O'Hare International Airport", 'JetBlue Flight 292']`

### 16. `5a8459aa5542996488c2e51e` — **constraint_or_hop_omission** (Bỏ sót điều kiện / thiếu bước suy luận (0 < evidence_recall < 1))
- **Câu hỏi**:  Kenneth Anderson served under the General who was which President of the United States?
- **Đáp án chuẩn**: `['34th']` | **Dự đoán**: `unknown` (F1=0.00)
- **Gold docs**: `['Kenneth Anderson (British Army officer)', 'Dwight D. Eisenhower']` | **Context docs**: `['George G. Finch', 'Ross Winans', 'Gran i General Consell', 'Benjamin Franklin Reinhart', 'John F. Anderson', 'Kenneth Anderson (British Army officer)', 'Noelle Bassi', 'Presidency of Ronald Reagan']`

### 17. `5abbcfaf5542993f40c73ba9` — **constraint_or_hop_omission** (Bỏ sót điều kiện / thiếu bước suy luận (0 < evidence_recall < 1))
- **Câu hỏi**: Nicole Gordon won a silver medal with Sara Petersen int he women's doubles at a competition held in what city?
- **Đáp án chuẩn**: `['Manchester']` | **Dự đoán**: `unknown` (F1=0.00)
- **Gold docs**: `['Nicole Gordon (badminton)', '2002 Commonwealth Games']` | **Context docs**: `['Nicole Gordon (badminton)', 'Lawrence A. Gordon', 'Sharon Walraven', 'Simon Aspelin', '2008 Swedish Open – Doubles', "Women's Nordic Football Championship", 'Rachel Willis-Sørensen', 'Nora Rocha', "2014 Rogers Cup – Women's Doubles", 'Diederik Simon', 'Powerlifting at the 2015 Pacific Games']`

### 18. `5a8af1e255429950cd6afc28` — **generation_or_hallucination** (Truy hồi đủ bằng chứng (evidence_all = 1) nhưng LLM trả lời sai / ảo giác)
- **Câu hỏi**: Who is the English Professional Footballer that is the niece of a former footballer born in the same place as where he plays? 
- **Đáp án chuẩn**: `['Trent Alexander-Arnold']` | **Dự đoán**: `unknown` (F1=0.00)
- **Gold docs**: `['John Alexander (footballer, born 1955)', 'Trent Alexander-Arnold']` | **Context docs**: `['Moina Mathers', "Amy O'Neill", 'John Cooper Clarke', 'Reza Mirkarimi', 'Dan Clark', 'Miles Barne (politician born 1718)', 'Edmund Robert Harris', 'Drew Sidora', "Jefferson's Tree of Liberty", 'Nick Powell', 'Trent Alexander-Arnold', 'John Alexander (footballer, born 1955)']`

### 19. `5a77c74155429967ab105291` — **generation_or_hallucination** (Truy hồi đủ bằng chứng (evidence_all = 1) nhưng LLM trả lời sai / ảo giác)
- **Câu hỏi**: Which band formed in England, Of Montreal or Vib Gyor?
- **Đáp án chuẩn**: `['Vib Gyor was a band that was formed in Leeds, England.']` | **Dự đoán**: `Vib Gyor` (F1=0.33)
- **Gold docs**: `['Of Montreal', 'Vib Gyor']` | **Context docs**: `['Vib Gyor', 'Of Montreal', 'Cult MTL', 'Destroyer (band)', 'The Secret (Vib Gyor EP)', 'Fallen (Vib Gyor song)', 'The White EP (Vib Gyor EP)', 'Billy Idol', 'The Gorgeous', 'Dover (band)']`

### 20. `5a8d838955429941ae14dfe5` — **generation_or_hallucination** (Truy hồi đủ bằng chứng (evidence_all = 1) nhưng LLM trả lời sai / ảo giác)
- **Câu hỏi**: Eleventh Dream Day and The Shins are both rock bands from where?
- **Đáp án chuẩn**: `['United States']` | **Dự đoán**: `unknown` (F1=0.00)
- **Gold docs**: `['The Shins', 'Eleventh Dream Day']` | **Context docs**: `['Carrie Fisher', 'Rosa Venus', 'Duet All Night Long', 'Eleventh Dream Day', 'The Shins', 'Beet (album)', 'Doug McCombs', 'Sunny Day Real Estate', 'Prairie School Freakout', 'Melvins']`
