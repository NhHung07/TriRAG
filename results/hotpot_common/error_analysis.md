# Phân tích lỗi — `hotpot_common`

## Phân bố các loại lỗi theo phương pháp

| method | n_total | n_wrong | missing_evidence | constraint_or_hop_omission | wrong_distractor | generation_or_hallucination |
|---|---|---|---|---|---|---|
| bm25 | 300 | 127 | 0 (0.0%) | 80 (63.0%) | 12 (9.4%) | 35 (27.6%) |
| dense | 300 | 86 | 0 (0.0%) | 33 (38.4%) | 2 (2.3%) | 51 (59.3%) |
| hybrid | 300 | 76 | 0 (0.0%) | 21 (27.6%) | 0 (0.0%) | 55 (72.4%) |
| lightrag | 300 | 86 | 0 (0.0%) | 25 (29.1%) | 4 (4.7%) | 57 (66.3%) |
| lightrag_global | 300 | 185 | 0 (0.0%) | 55 (29.7%) | 110 (59.5%) | 20 (10.8%) |
| lightrag_local | 300 | 94 | 0 (0.0%) | 35 (37.2%) | 8 (8.5%) | 51 (54.3%) |
| lightrag_naive | 300 | 82 | 0 (0.0%) | 20 (24.4%) | 4 (4.9%) | 58 (70.7%) |
| raptor | 300 | 85 | 0 (0.0%) | 27 (31.8%) | 1 (1.2%) | 57 (67.1%) |
| raptor_hybrid | 300 | 95 | 0 (0.0%) | 34 (35.8%) | 0 (0.0%) | 61 (64.2%) |
| raptor_traversal | 300 | 242 | 0 (0.0%) | 68 (28.1%) | 145 (59.9%) | 29 (12.0%) |
| sgrag | 300 | 82 | 0 (0.0%) | 21 (25.6%) | 5 (6.1%) | 56 (68.3%) |

## Phương pháp: `bm25` (127/300 câu F1 < 0.5)

### 1. `5a86458b5542991e771815ec` — **constraint_or_hop_omission** (Bỏ sót điều kiện / thiếu bước suy luận (0 < evidence_recall < 1))
- **Câu hỏi**: What is the population of the city where the Akademisches Kunstmuseum is?
- **Đáp án chuẩn**: `['300,000']` | **Dự đoán**: `unknown` (F1=0.00)
- **Gold docs**: `['Akademisches Kunstmuseum', 'Bonn']` | **Context docs**: `['Akademisches Kunstmuseum', 'Longkou', 'Biloxi, Mississippi', 'Union Township, Clinton County, Ohio', 'Nan, Thailand']`

### 2. `5ac3bab155429939154138fb` — **generation_or_hallucination** (Truy hồi đủ bằng chứng (evidence_all = 1) nhưng LLM trả lời sai / ảo giác)
- **Câu hỏi**: The House of Hanover held the British throne until after Victoria's death, when it was past to the dynasty that ruled which duchy?
- **Đáp án chuẩn**: `['Ernestine']` | **Dự đoán**: `Saxe-Coburg and Gotha` (F1=0.00)
- **Gold docs**: `['House of Hanover', 'House of Saxe-Coburg and Gotha']` | **Context docs**: `['House of Hanover', 'List of consorts of Tuscany', 'Ernest Augustus, King of Hanover', 'Duchy of Bernstadt', 'House of Saxe-Coburg and Gotha']`

### 3. `5a886886554299206df2b258` — **generation_or_hallucination** (Truy hồi đủ bằng chứng (evidence_all = 1) nhưng LLM trả lời sai / ảo giác)
- **Câu hỏi**: What is the international football competition for women that Liu Ailing played in the 1991,1995, 1999 editions?
- **Đáp án chuẩn**: `['international football competition']` | **Dự đoán**: `FIFA Women's World Cup` (F1=0.00)
- **Gold docs**: `['Liu Ailing', "FIFA Women's World Cup"]` | **Context docs**: `['Liu Ailing', "FIFA Women's World Cup", 'EAFF E-1 Football Championship', "Togo women's national football team", 'EAFF E-1 Football Championship (women)']`

### 4. `5ab33ef955429969a97a810e` — **constraint_or_hop_omission** (Bỏ sót điều kiện / thiếu bước suy luận (0 < evidence_recall < 1))
- **Câu hỏi**: Corn Ranch is a spaceport where test flights are carried out by a company headquartered in what state?
- **Đáp án chuẩn**: `['Washington']` | **Dự đoán**: `unknown` (F1=0.00)
- **Gold docs**: `['Corn Ranch', 'Blue Origin']` | **Context docs**: `['Corn Ranch', 'De Havilland Sprite', 'H-T Ranch', 'Apollo 7', 'Project Highwater']`

### 5. `5a8b128455429971feec463b` — **constraint_or_hop_omission** (Bỏ sót điều kiện / thiếu bước suy luận (0 < evidence_recall < 1))
- **Câu hỏi**: What city is the women's Vans Triple Crown of Surfing event hosted at?
- **Đáp án chuẩn**: `['City and County of Honolulu']` | **Dự đoán**: `Haleiwa Ali'i Beach Park, Sunset Beach, and Honolua Bay, Maui` (F1=0.13)
- **Gold docs**: `['Triple Crown of Surfing', 'Haleiwa, Hawaii']` | **Context docs**: `['Triple Crown of Surfing', 'Reef Hawaiian Pro', 'Triple Crown College Baseball League', 'Triple Crown of Acting', 'Andy Irons']`

### 6. `5addffff5542992200553bdd` — **constraint_or_hop_omission** (Bỏ sót điều kiện / thiếu bước suy luận (0 < evidence_recall < 1))
- **Câu hỏi**: How many Academy Awards did the film, in which Jimmy Bryant provided the singing voice for the character Tony, win ?
- **Đáp án chuẩn**: `['10']` | **Dự đoán**: `unknown` (F1=0.00)
- **Gold docs**: `['Jimmy Bryant (singer)', 'West Side Story (film)']` | **Context docs**: `['Jimmy Bryant (singer)', 'Scar (Disney)', 'Geoffrey Rush', 'Cate Blanchett', 'Zachary Throne']`

### 7. `5adfdef9554299025d62a36b` — **constraint_or_hop_omission** (Bỏ sót điều kiện / thiếu bước suy luận (0 < evidence_recall < 1))
- **Câu hỏi**: Where was the first governor after the The Missouri Compromise from?
- **Đáp án chuẩn**: `['Bath, Maine']` | **Dự đoán**: `unknown` (F1=0.00)
- **Gold docs**: `['Maine gubernatorial election, 1820', 'William King (governor)']` | **Context docs**: `['Maine gubernatorial election, 1820', 'Missouri Compromise', 'Henry Smith Lane', 'Anti-Nebraska movement', 'Compromise of 1790']`

### 8. `5ab9d6ef5542994dbf01985b` — **generation_or_hallucination** (Truy hồi đủ bằng chứng (evidence_all = 1) nhưng LLM trả lời sai / ảo giác)
- **Câu hỏi**: What country of origin does  Dana Ivey and Two Weeks Notice have in common?
- **Đáp án chuẩn**: `['American']` | **Dự đoán**: `United States` (F1=0.00)
- **Gold docs**: `['Dana Ivey', 'Two Weeks Notice']` | **Context docs**: `['Dana Ivey', 'Dana (surname)', 'Two Weeks Notice', 'Two Weeks (The Office)', 'NOTAM']`

### 9. `5a886b7555429938390d3f4d` — **constraint_or_hop_omission** (Bỏ sót điều kiện / thiếu bước suy luận (0 < evidence_recall < 1))
- **Câu hỏi**: When did the party inspired by Cacareco begin in Canada?
- **Đáp án chuẩn**: `['1960s']` | **Dự đoán**: `unknown` (F1=0.00)
- **Gold docs**: `['Cacareco', 'Rhinoceros Party of Canada (1963–93)']` | **Context docs**: `['Cacareco', 'National Advancement Party of Canada', 'The New Canada', 'Eighteenth government of Israel', 'Revolutionary Communist Party of Canada']`

### 10. `5adfa92d55429942ec259ae0` — **constraint_or_hop_omission** (Bỏ sót điều kiện / thiếu bước suy luận (0 < evidence_recall < 1))
- **Câu hỏi**: Are both Superdrag and Collective Soul rock bands?
- **Đáp án chuẩn**: `['yes']` | **Dự đoán**: `unknown` (F1=0.00)
- **Gold docs**: `['Superdrag', 'Collective Soul']` | **Context docs**: `['Post-grunge', 'Collective Soul 2013 Tour', 'Collective Soul', 'Collective Soul (2009 album)', 'Collective Soul (1995 album)']`

### 11. `5a8af1e255429950cd6afc28` — **generation_or_hallucination** (Truy hồi đủ bằng chứng (evidence_all = 1) nhưng LLM trả lời sai / ảo giác)
- **Câu hỏi**: Who is the English Professional Footballer that is the niece of a former footballer born in the same place as where he plays? 
- **Đáp án chuẩn**: `['Trent Alexander-Arnold']` | **Dự đoán**: `unknown` (F1=0.00)
- **Gold docs**: `['John Alexander (footballer, born 1955)', 'Trent Alexander-Arnold']` | **Context docs**: `['Gordon Burns (footballer)', 'Trent Alexander-Arnold', 'John Alexander (footballer, born 1955)', 'John Logan (footballer, born 1912)', 'Liu Ailing']`

### 12. `5ae694a15542991bbc976141` — **wrong_distractor** (Truy hồi nhầm tài liệu nhiễu (không có tài liệu vàng))
- **Câu hỏi**: Why is Minister Pool important to Black Country and the West Midlands in England?
- **Đáp án chuẩn**: `['defence of the Cathedral']` | **Dự đoán**: `unknown` (F1=0.00)
- **Gold docs**: `['Minster Pool', 'Lichfield Cathedral']` | **Context docs**: `['Dudley Zoo', 'Tipton', 'Walsall', 'Black Country Living Museum', "Ryan's Gig Guide"]`

### 13. `5a884adb5542996e4f308938` — **constraint_or_hop_omission** (Bỏ sót điều kiện / thiếu bước suy luận (0 < evidence_recall < 1))
- **Câu hỏi**: Are Eryngium and Arnebia in the same kingdom of life forms?
- **Đáp án chuẩn**: `['yes']` | **Dự đoán**: `unknown` (F1=0.00)
- **Gold docs**: `['Eryngium', 'Arnebia']` | **Context docs**: `['Chao (Sonic)', 'Eryngium', 'Digital ecology', 'Diet in Hinduism', 'First Life (TV series)']`

### 14. `5a78b209554299148911f93e` — **constraint_or_hop_omission** (Bỏ sót điều kiện / thiếu bước suy luận (0 < evidence_recall < 1))
- **Câu hỏi**: Which playwright lived a longer life, Edward Albee or J. M. Barrie?
- **Đáp án chuẩn**: `['Edward Franklin Albee III']` | **Dự đoán**: `unknown` (F1=0.00)
- **Gold docs**: `['Edward Albee', 'J. M. Barrie']` | **Context docs**: `['Edward F. Albee Foundation', 'Finding the Sun', 'Reed A. Albee', 'Edward Albee', 'The Zoo Story']`

### 15. `5ab9be4f554299753720f843` — **generation_or_hallucination** (Truy hồi đủ bằng chứng (evidence_all = 1) nhưng LLM trả lời sai / ảo giác)
- **Câu hỏi**: What land elevation does Khunyang Chhish and Ismoil Somoni Peak have in common?
- **Đáp án chuẩn**: `['mountain']` | **Dự đoán**: `unknown` (F1=0.00)
- **Gold docs**: `['Khunyang Chhish', 'Ismoil Somoni Peak']` | **Context docs**: `['Pumari Chhish', 'Ismoil Somoni Peak', 'Khunyang Chhish', 'Lenin Peak', 'Ismoili Somoni']`

### 16. `5a7a4f335542990198eaf11e` — **generation_or_hallucination** (Truy hồi đủ bằng chứng (evidence_all = 1) nhưng LLM trả lời sai / ảo giác)
- **Câu hỏi**: Who is from farther west, Kings of Convenience or Belle and Sebastian?
- **Đáp án chuẩn**: `['Belle and Sebastian']` | **Dự đoán**: `unknown` (F1=0.00)
- **Gold docs**: `['Kings of Convenience', 'Belle and Sebastian']` | **Context docs**: `['Kings of Convenience', 'Storytelling (Belle and Sebastian album)', 'Belle and Sebastian', 'Eureka, Nunavut', 'Fort Gibson']`

### 17. `5a8fa2955542992414482b11` — **generation_or_hallucination** (Truy hồi đủ bằng chứng (evidence_all = 1) nhưng LLM trả lời sai / ảo giác)
- **Câu hỏi**: Which film was directed by Wayne Coles-Janess, Tender Fictions or Bougainville – Our Island Our Fight?
- **Đáp án chuẩn**: `['Bougainville']` | **Dự đoán**: `Bougainville – Our Island Our Fight` (F1=0.29)
- **Gold docs**: `['Tender Fictions', 'Bougainville – Our Island Our Fight']` | **Context docs**: `['Bougainville – Our Island Our Fight', 'Wayne Coles-Janess', 'Tender Fictions', 'Life at the End of the Rainbow', 'In the Shadow of the Palms']`

### 18. `5a8e341c5542995085b373d6` — **constraint_or_hop_omission** (Bỏ sót điều kiện / thiếu bước suy luận (0 < evidence_recall < 1))
- **Câu hỏi**: Were either Hou Hsiao-hsien or Kenny Ortega winners of an Academy Award?
- **Đáp án chuẩn**: `['no']` | **Dự đoán**: `unknown` (F1=0.00)
- **Gold docs**: `['Hou Hsiao-hsien', 'Kenny Ortega']` | **Context docs**: `['Cute Girl', 'Hou Hsiao-hsien', 'The Assassin (2015 film)', 'Flight of the Red Balloon', 'The Time to Live and the Time to Die']`

### 19. `5ac308135542990b17b154f4` — **generation_or_hallucination** (Truy hồi đủ bằng chứng (evidence_all = 1) nhưng LLM trả lời sai / ảo giác)
- **Câu hỏi**: Christopher I of Denmark succeeded his brother, who was king during what period?
- **Đáp án chuẩn**: `['1241 until his death in 1250']` | **Dự đoán**: `1250–1252` (F1=0.00)
- **Gold docs**: `['Christopher I of Denmark', 'Eric IV of Denmark']` | **Context docs**: `['Christopher I of Denmark', 'Eric IV of Denmark', 'Eric III of Denmark', 'King Kang of Chu', 'Eric II of Denmark']`

### 20. `5abb17e75542996cc5e49fa2` — **constraint_or_hop_omission** (Bỏ sót điều kiện / thiếu bước suy luận (0 < evidence_recall < 1))
- **Câu hỏi**: What city is the the Iranian Airlines involved in the 1993 Tehran mid-air collision based out of?
- **Đáp án chuẩn**: `['Tehran, Iran']` | **Dự đoán**: `unknown` (F1=0.00)
- **Gold docs**: `['1993 Tehran mid-air collision', 'Iran Air Tours']` | **Context docs**: `['1993 Tehran mid-air collision', 'Charkhi Dadri mid-air collision', '1948 Northwood mid-air collision', 'Bukovyna Airlines', '1993 Auckland mid-air collision']`

## Phương pháp: `dense` (86/300 câu F1 < 0.5)

### 1. `5adf043b5542993a75d263d4` — **generation_or_hallucination** (Truy hồi đủ bằng chứng (evidence_all = 1) nhưng LLM trả lời sai / ảo giác)
- **Câu hỏi**: Which American cable news and talk radio host was the former GOP representative
- **Đáp án chuẩn**: `['Charles Joseph']` | **Dự đoán**: `Joe Scarborough` (F1=0.00)
- **Gold docs**: `['Morning Joe', 'Joe Scarborough']` | **Context docs**: `['Joe Scarborough', 'Sean Hannity', 'Ronn Owens', 'Morning Joe', 'David Letterman']`

### 2. `5a7f38e255429930675136b6` — **generation_or_hallucination** (Truy hồi đủ bằng chứng (evidence_all = 1) nhưng LLM trả lời sai / ảo giác)
- **Câu hỏi**: The Ronkonkama railroad station and the town of Islip, New York are near?
- **Đáp án chuẩn**: `['Long Island']` | **Dự đoán**: `Ronkonkoma, New York` (F1=0.00)
- **Gold docs**: `['Ronkonkoma (LIRR station)', 'Ronkonkoma, New York']` | **Context docs**: `['Ronkonkoma, New York', 'Ronkonkoma (LIRR station)', 'Long Island Electric Railway', 'Erie Railroad Depot (Rochester, New York)', 'Lacona Railroad Station and Depot']`

### 3. `5a8f51185542992414482a3d` — **constraint_or_hop_omission** (Bỏ sót điều kiện / thiếu bước suy luận (0 < evidence_recall < 1))
- **Câu hỏi**: The primary jockey of Binocular was Champion Jockey how many consecutive times?
- **Đáp án chuẩn**: `['20']` | **Dự đoán**: `unknown` (F1=0.00)
- **Gold docs**: `['Binocular (horse)', 'Tony McCoy']` | **Context docs**: `['Binocular (horse)', 'British flat racing Champion Jockey', 'German flat racing Champion Jockey', 'Fred Winter', 'Irish jump racing Champion Jockey']`

### 4. `5ae54c085542992663a4f1c4` — **constraint_or_hop_omission** (Bỏ sót điều kiện / thiếu bước suy luận (0 < evidence_recall < 1))
- **Câu hỏi**: What are some other areas that share a common deer species with the forests of Mara and Mondrem?
- **Đáp án chuẩn**: `['New Zealand, Canada, the United States, the Falkland Islands, and Peru.']` | **Dự đoán**: `Peru, Uruguay, and Argentina` (F1=0.31)
- **Gold docs**: `['Forests of Mara and Mondrem', 'Fallow deer']` | **Context docs**: `['Forests of Mara and Mondrem', 'Marsh deer', 'Red deer', 'Moose', 'Visayan spotted deer']`

### 5. `5abbcfaf5542993f40c73ba9` — **constraint_or_hop_omission** (Bỏ sót điều kiện / thiếu bước suy luận (0 < evidence_recall < 1))
- **Câu hỏi**: Nicole Gordon won a silver medal with Sara Petersen int he women's doubles at a competition held in what city?
- **Đáp án chuẩn**: `['Manchester']` | **Dự đoán**: `unknown` (F1=0.00)
- **Gold docs**: `['Nicole Gordon (badminton)', '2002 Commonwealth Games']` | **Context docs**: `['Nicole Gordon (badminton)', 'Sharon Walraven', 'Simon Aspelin', '2008 Swedish Open – Doubles', "Women's Nordic Football Championship"]`

### 6. `5a78b209554299148911f93e` — **generation_or_hallucination** (Truy hồi đủ bằng chứng (evidence_all = 1) nhưng LLM trả lời sai / ảo giác)
- **Câu hỏi**: Which playwright lived a longer life, Edward Albee or J. M. Barrie?
- **Đáp án chuẩn**: `['Edward Franklin Albee III']` | **Dự đoán**: `J. M. Barrie` (F1=0.00)
- **Gold docs**: `['Edward Albee', 'J. M. Barrie']` | **Context docs**: `['Edward Albee', 'J. M. Barrie', 'Reed A. Albee', 'The Zoo Story', "Edward Albee's At Home at the Zoo"]`

### 7. `5a8141cc55429938b6142316` — **generation_or_hallucination** (Truy hồi đủ bằng chứng (evidence_all = 1) nhưng LLM trả lời sai / ảo giác)
- **Câu hỏi**: Are both Cynthia Mort and George Archainbaud American?
- **Đáp án chuẩn**: `['yes']` | **Dự đoán**: `No` (F1=0.00)
- **Gold docs**: `['Cynthia Mort', 'George Archainbaud']` | **Context docs**: `['George Archainbaud', 'Cynthia Mort', 'Alias French Gertie', 'Armand Castelmary', 'Marisha Chamberlin']`

### 8. `5a72af155542992359bc316c` — **constraint_or_hop_omission** (Bỏ sót điều kiện / thiếu bước suy luận (0 < evidence_recall < 1))
- **Câu hỏi**: What movie included Robin Williams along with Joshua Aaron Charles, set in 1959 at a Vermont boarding school?
- **Đáp án chuẩn**: `['Dead Poets Society']` | **Dự đoán**: `unknown` (F1=0.00)
- **Gold docs**: `['Josh Charles', 'Dead Poets Society']` | **Context docs**: `['Dead Poets Society', 'A Christmas Carol (2009 film)', 'West Side Story (film)', 'In Country', 'Remember the Titans']`

### 9. `5ab741005542992aa3b8c800` — **generation_or_hallucination** (Truy hồi đủ bằng chứng (evidence_all = 1) nhưng LLM trả lời sai / ảo giác)
- **Câu hỏi**: Dan Hurley is the brother of which head coach of Arizona State's men's basketball team?
- **Đáp án chuẩn**: `['Robert Matthew Hurley']` | **Dự đoán**: `Bobby Hurley` (F1=0.40)
- **Gold docs**: `['Dan Hurley', 'Bobby Hurley']` | **Context docs**: `['Bobby Hurley', 'Dan Hurley', 'Bob Hurley', 'Nate Oats', 'Tim Esmay']`

### 10. `5a80e468554299260e20a1a9` — **generation_or_hallucination** (Truy hồi đủ bằng chứng (evidence_all = 1) nhưng LLM trả lời sai / ảo giác)
- **Câu hỏi**: Was Suzanne Chun Oakland a member of the upper of lower chamber of the Hawaii State Legislature?
- **Đáp án chuẩn**: `['lower chamber']` | **Dự đoán**: `Both` (F1=0.00)
- **Gold docs**: `['Suzanne Chun Oakland', 'Hawaii Senate']` | **Context docs**: `['Suzanne Chun Oakland', 'Hawaii Senate', 'Hawaii State Legislature', 'Hawaii State Capitol', 'Alaska Legislature']`

### 11. `5ab4774d5542991751b4d781` — **generation_or_hallucination** (Truy hồi đủ bằng chứng (evidence_all = 1) nhưng LLM trả lời sai / ảo giác)
- **Câu hỏi**: Crash is similar to what 16th century British card game in the sense that there is no betting?
- **Đáp án chuẩn**: `['In Crash, there is no betting, as in Brag']` | **Dự đoán**: `unknown` (F1=0.00)
- **Gold docs**: `['Crash (card game)', 'Three card brag']` | **Context docs**: `['Crash (card game)', 'Three card brag', 'Put (card game)', 'Triomphe', 'Écarté']`

### 12. `5a7dedef5542995f4f40231a` — **generation_or_hallucination** (Truy hồi đủ bằng chứng (evidence_all = 1) nhưng LLM trả lời sai / ảo giác)
- **Câu hỏi**: Which English actor, comedian and singer is featured in Chalk and Cheese?
- **Đáp án chuẩn**: `['Michael Patrick Smith']` | **Dự đoán**: `Michael Crawford` (F1=0.40)
- **Gold docs**: `['Chalk and Cheese', 'Michael Crawford']` | **Context docs**: `['Chalk and Cheese', 'Ken Barrie', 'Michael Crawford', 'Richard Cheese', 'Robin Chalk']`

### 13. `5a7b76225542997c3ec9719c` — **generation_or_hallucination** (Truy hồi đủ bằng chứng (evidence_all = 1) nhưng LLM trả lời sai / ảo giác)
- **Câu hỏi**: What documentary has more creators, The Devil Came on Horseback or My Best Fiend?
- **Đáp án chuẩn**: `['The Devil Came on Horseback']` | **Dự đoán**: `unknown` (F1=0.00)
- **Gold docs**: `['The Devil Came on Horseback', 'My Best Fiend']` | **Context docs**: `['The Devil Came on Horseback', 'My Best Fiend', 'Brian Steidle', 'Jane I. Wells', '3 Generations (nonprofit)']`

### 14. `5ac308135542990b17b154f4` — **generation_or_hallucination** (Truy hồi đủ bằng chứng (evidence_all = 1) nhưng LLM trả lời sai / ảo giác)
- **Câu hỏi**: Christopher I of Denmark succeeded his brother, who was king during what period?
- **Đáp án chuẩn**: `['1241 until his death in 1250']` | **Dự đoán**: `1252` (F1=0.00)
- **Gold docs**: `['Christopher I of Denmark', 'Eric IV of Denmark']` | **Context docs**: `['Christopher I of Denmark', 'Eric IV of Denmark', 'Eric III of Denmark', 'Harald II of Denmark', 'Eric II of Denmark']`

### 15. `5addffff5542992200553bdd` — **constraint_or_hop_omission** (Bỏ sót điều kiện / thiếu bước suy luận (0 < evidence_recall < 1))
- **Câu hỏi**: How many Academy Awards did the film, in which Jimmy Bryant provided the singing voice for the character Tony, win ?
- **Đáp án chuẩn**: `['10']` | **Dự đoán**: `unknown` (F1=0.00)
- **Gold docs**: `['Jimmy Bryant (singer)', 'West Side Story (film)']` | **Context docs**: `['Jimmy Bryant (singer)', 'Triple Crown of Acting', 'Holly Hunter', 'Zachary Throne', 'Geoffrey Rush']`

### 16. `5a84f06f5542994c784dda92` — **generation_or_hallucination** (Truy hồi đủ bằng chứng (evidence_all = 1) nhưng LLM trả lời sai / ảo giác)
- **Câu hỏi**: What type of community does Bob Hope Airport and Boeing Field have in common?
- **Đáp án chuẩn**: `['public']` | **Dự đoán**: `unknown` (F1=0.00)
- **Gold docs**: `['Bob Hope Airport', 'Boeing Field']` | **Context docs**: `['Boeing Field', 'Bob Hope Airport', 'Burbank–Bob Hope Airport station', 'Bob Hope School', 'Boeing Plant 2']`

### 17. `5a78d38455429970f5fffd94` — **constraint_or_hop_omission** (Bỏ sót điều kiện / thiếu bước suy luận (0 < evidence_recall < 1))
- **Câu hỏi**: Who is one other client that is represented by the same person that also represents a barrister at Doughty Street Chambers?
- **Đáp án chuẩn**: `['Angelina Jolie']` | **Dự đoán**: `Julian Assange` (F1=0.00)
- **Gold docs**: `['Justin Smith (milliner)', 'Amal Clooney']` | **Context docs**: `['Doughty Street Chambers', 'Doughty Street', 'Edward Fitzgerald (barrister)', 'Amal Clooney', 'Doreen Ketchens']`

### 18. `5ab9d6ef5542994dbf01985b` — **generation_or_hallucination** (Truy hồi đủ bằng chứng (evidence_all = 1) nhưng LLM trả lời sai / ảo giác)
- **Câu hỏi**: What country of origin does  Dana Ivey and Two Weeks Notice have in common?
- **Đáp án chuẩn**: `['American']` | **Dự đoán**: `United States` (F1=0.00)
- **Gold docs**: `['Dana Ivey', 'Two Weeks Notice']` | **Context docs**: `['Dana Ivey', 'Two Weeks Notice', 'Wengie', 'Dover (band)', 'RaVaughn']`

### 19. `5abe731255429965af743f0e` — **generation_or_hallucination** (Truy hồi đủ bằng chứng (evidence_all = 1) nhưng LLM trả lời sai / ảo giác)
- **Câu hỏi**: What profession does Matt Thiessen and George Thorogood have in common?
- **Đáp án chuẩn**: `['musician']` | **Dự đoán**: `musician, singer and songwriter` (F1=0.40)
- **Gold docs**: `['Matt Thiessen', 'George Thorogood']` | **Context docs**: `['George Thorogood', 'Matt Thiessen', '2120 South Michigan Ave.', 'Better Than the Rest', 'George Thorogood and the Destroyers (album)']`

### 20. `5ade636255429939a52fe896` — **generation_or_hallucination** (Truy hồi đủ bằng chứng (evidence_all = 1) nhưng LLM trả lời sai / ảo giác)
- **Câu hỏi**: Kresy, which roughly was a part of the land beyond the so-called Curson Line, was drawn for what reason?
- **Đáp án chuẩn**: `['demarcation line between the newly emerging states, the Second Polish Republic, and the Soviet Union']` | **Dự đoán**: `To serve as a diplomatic basis for the future border agreement` (F1=0.00)
- **Gold docs**: `['Kresy', 'Curzon Line']` | **Context docs**: `['Kresy', 'Curzon Line', 'New York – New Jersey Line War', 'Lindon (Middle-earth)', 'Front Range']`

## Phương pháp: `hybrid` (76/300 câu F1 < 0.5)

### 1. `5a7616755542992d0ec06028` — **generation_or_hallucination** (Truy hồi đủ bằng chứng (evidence_all = 1) nhưng LLM trả lời sai / ảo giác)
- **Câu hỏi**: Where is the county seat for people living in Henderson Point, Mississippi?
- **Đáp án chuẩn**: `['Gulfport, Biloxi']` | **Dự đoán**: `unknown` (F1=0.00)
- **Gold docs**: `['Henderson Point, Mississippi', 'Biloxi, Mississippi']` | **Context docs**: `['Henderson Point, Mississippi', 'Biloxi, Mississippi', 'Henderson, Texas', 'Paulding, Mississippi', 'Garrard County, Kentucky']`

### 2. `5ae694a15542991bbc976141` — **constraint_or_hop_omission** (Bỏ sót điều kiện / thiếu bước suy luận (0 < evidence_recall < 1))
- **Câu hỏi**: Why is Minister Pool important to Black Country and the West Midlands in England?
- **Đáp án chuẩn**: `['defence of the Cathedral']` | **Dự đoán**: `unknown` (F1=0.00)
- **Gold docs**: `['Minster Pool', 'Lichfield Cathedral']` | **Context docs**: `['Minster Pool', 'Brierley Hill', 'Walsall', "Ryan's Gig Guide", 'Black Country Living Museum']`

### 3. `5a80e468554299260e20a1a9` — **generation_or_hallucination** (Truy hồi đủ bằng chứng (evidence_all = 1) nhưng LLM trả lời sai / ảo giác)
- **Câu hỏi**: Was Suzanne Chun Oakland a member of the upper of lower chamber of the Hawaii State Legislature?
- **Đáp án chuẩn**: `['lower chamber']` | **Dự đoán**: `Both` (F1=0.00)
- **Gold docs**: `['Suzanne Chun Oakland', 'Hawaii Senate']` | **Context docs**: `['Suzanne Chun Oakland', 'Hawaii Senate', 'Hawaii State Legislature', 'Hawaii State Capitol', 'Maryland General Assembly']`

### 4. `5a84cf175542992a431d1aa2` — **generation_or_hallucination** (Truy hồi đủ bằng chứng (evidence_all = 1) nhưng LLM trả lời sai / ảo giác)
- **Câu hỏi**: Which band has more constant members, Lilys or Ratatat?
- **Đáp án chuẩn**: `['Ratatat']` | **Dự đoán**: `Nitty Gritty Dirt Band` (F1=0.00)
- **Gold docs**: `['Lilys', 'Ratatat']` | **Context docs**: `['Lilys', 'Ratatat', 'Precollection', 'Holopaw', 'Nitty Gritty Dirt Band']`

### 5. `5abd81ff5542993062266cb3` — **generation_or_hallucination** (Truy hồi đủ bằng chứng (evidence_all = 1) nhưng LLM trả lời sai / ảo giác)
- **Câu hỏi**: What do the Church of St. Mary of the Spring and Hagia Irene have in common?
- **Đáp án chuẩn**: `['Greek Eastern Orthodox church']` | **Dự đoán**: `Eastern Orthodox sanctuary in Istanbul, Turkey` (F1=0.40)
- **Gold docs**: `['Church of St. Mary of the Spring (Istanbul)', 'Hagia Irene']` | **Context docs**: `['Hagia Irene', 'Church of St. Mary of the Spring (Istanbul)', 'First Council of Constantinople', 'Hydrangea', "St Mark's Basilica"]`

### 6. `5abd05e655429965836004f1` — **constraint_or_hop_omission** (Bỏ sót điều kiện / thiếu bước suy luận (0 < evidence_recall < 1))
- **Câu hỏi**: What was the companion piece that Poe's brother published?
- **Đáp án chuẩn**: `['"The Whalestoe Letters"']` | **Dự đoán**: `House of Leaves` (F1=0.00)
- **Gold docs**: `['Haunted (Poe album)', 'House of Leaves']` | **Context docs**: `['A Predicament', 'Haunted (Poe album)', 'A God in Ruins (novel)', 'The Padlock', 'The Spectre Knight']`

### 7. `5ade7fa3554299728e26c727` — **constraint_or_hop_omission** (Bỏ sót điều kiện / thiếu bước suy luận (0 < evidence_recall < 1))
- **Câu hỏi**: what is the english name of Émile Verdets editorial?
- **Đáp án chuẩn**: `['Annals of Chemistry and of Physics']` | **Dự đoán**: `Annales de chimie et de physique` (F1=0.00)
- **Gold docs**: `['Émile Verdet', 'Annales de chimie et de physique']` | **Context docs**: `['Émile Verdet', 'National Review', 'Esquire (magazine)', 'Bret Easton Ellis', 'December (magazine)']`

### 8. `5ac2a3c7554299218029dadb` — **generation_or_hallucination** (Truy hồi đủ bằng chứng (evidence_all = 1) nhưng LLM trả lời sai / ảo giác)
- **Câu hỏi**: Which genus has more species in it, Othonna or Stangeria?
- **Đáp án chuẩn**: `['Othonna']` | **Dự đoán**: `unknown` (F1=0.00)
- **Gold docs**: `['Othonna', 'Stangeria']` | **Context docs**: `['Othonna', 'Stangeria', 'Stangeriaceae', 'Othonna capensis', 'Hydrangea']`

### 9. `5a79bed05542994bb9457053` — **generation_or_hallucination** (Truy hồi đủ bằng chứng (evidence_all = 1) nhưng LLM trả lời sai / ảo giác)
- **Câu hỏi**: Who is younger, Dan Bejar and Makoto Koshinaka?
- **Đáp án chuẩn**: `['Makoto, born July 15, 1980']` | **Dự đoán**: `Makoto Koshinaka` (F1=0.29)
- **Gold docs**: `['Dan Bejar', 'Makoto Koshinaka']` | **Context docs**: `['Makoto Koshinaka', 'Dan Bejar', 'Destroyer (band)', 'Hello, Blue Roses', 'Whiteout Conditions']`

### 10. `5add78bf5542992ae4cec57b` — **generation_or_hallucination** (Truy hồi đủ bằng chứng (evidence_all = 1) nhưng LLM trả lời sai / ảo giác)
- **Câu hỏi**: In between Thomas Anders and Micky Dolenz, who was the a vocalist of the Monkees?
- **Đáp án chuẩn**: `['George Michael Dolenz']` | **Dự đoán**: `Micky Dolenz` (F1=0.40)
- **Gold docs**: `['Thomas Anders', 'Micky Dolenz']` | **Context docs**: `['Micky Dolenz', 'Thomas Anders', 'Oh My My (The Monkees song)', 'Tear Drop City', 'Dolenz, Jones, Boyce &amp; Hart']`

### 11. `5abe731255429965af743f0e` — **generation_or_hallucination** (Truy hồi đủ bằng chứng (evidence_all = 1) nhưng LLM trả lời sai / ảo giác)
- **Câu hỏi**: What profession does Matt Thiessen and George Thorogood have in common?
- **Đáp án chuẩn**: `['musician']` | **Dự đoán**: `musician, singer and songwriter` (F1=0.40)
- **Gold docs**: `['Matt Thiessen', 'George Thorogood']` | **Context docs**: `['George Thorogood', 'Matt Thiessen', 'George Thorogood and the Destroyers (album)', '2120 South Michigan Ave.', 'Rebuild (song)']`

### 12. `5adbe1b355429944faac23a0` — **generation_or_hallucination** (Truy hồi đủ bằng chứng (evidence_all = 1) nhưng LLM trả lời sai / ảo giác)
- **Câu hỏi**: Who wrote shorter stories, Raymond Carver or Lydia Davis?
- **Đáp án chuẩn**: `['Lydia Davis']` | **Dự đoán**: `unknown` (F1=0.00)
- **Gold docs**: `['Lydia Davis', 'Raymond Carver']` | **Context docs**: `['Lydia Davis', 'Raymond Carver', 'Raymond Carver bibliography', "Where I'm Calling From", 'Little Things (short story)']`

### 13. `5a886b7555429938390d3f4d` — **generation_or_hallucination** (Truy hồi đủ bằng chứng (evidence_all = 1) nhưng LLM trả lời sai / ảo giác)
- **Câu hỏi**: When did the party inspired by Cacareco begin in Canada?
- **Đáp án chuẩn**: `['1960s']` | **Dự đoán**: `1963` (F1=0.00)
- **Gold docs**: `['Cacareco', 'Rhinoceros Party of Canada (1963–93)']` | **Context docs**: `['Cacareco', 'History of the United States Republican Party', 'Rhinoceros Party of Canada (1963–93)', 'Revolutionary Communist Party of Canada', 'Open House Party']`

### 14. `5aba67c255429955dce3ee10` — **generation_or_hallucination** (Truy hồi đủ bằng chứng (evidence_all = 1) nhưng LLM trả lời sai / ảo giác)
- **Câu hỏi**: Both The Badgeman and +44 were bands concieved in which country?
- **Đáp án chuẩn**: `['United Kingdom']` | **Dự đoán**: `unknown` (F1=0.00)
- **Gold docs**: `['The Badgeman', '+44 (band)']` | **Context docs**: `['+44 (band)', 'The Badgeman', '+44 discography', 'Travis Barker', 'When Your Heart Stops Beating']`

### 15. `5a7a96555542990198eaf159` — **generation_or_hallucination** (Truy hồi đủ bằng chứng (evidence_all = 1) nhưng LLM trả lời sai / ảo giác)
- **Câu hỏi**: Who starred in more films Margaret Landon or Elizabeth Taylor?
- **Đáp án chuẩn**: `['Dame Elizabeth Rosemond Taylor']` | **Dự đoán**: `unknown` (F1=0.00)
- **Gold docs**: `['Margaret Landon', 'Elizabeth Taylor']` | **Context docs**: `['Elizabeth Taylor', 'Margaret Landon', 'Anna and the King of Siam (film)', 'The King and I (1956 film)', 'Cate Blanchett']`

### 16. `5a78d38455429970f5fffd94` — **constraint_or_hop_omission** (Bỏ sót điều kiện / thiếu bước suy luận (0 < evidence_recall < 1))
- **Câu hỏi**: Who is one other client that is represented by the same person that also represents a barrister at Doughty Street Chambers?
- **Đáp án chuẩn**: `['Angelina Jolie']` | **Dự đoán**: `Julian Assange` (F1=0.00)
- **Gold docs**: `['Justin Smith (milliner)', 'Amal Clooney']` | **Context docs**: `['Amal Clooney', 'Edward Fitzgerald (barrister)', 'Doughty Street Chambers', 'Shahram Taghavi', 'Doughty Street']`

### 17. `5a7b76225542997c3ec9719c` — **generation_or_hallucination** (Truy hồi đủ bằng chứng (evidence_all = 1) nhưng LLM trả lời sai / ảo giác)
- **Câu hỏi**: What documentary has more creators, The Devil Came on Horseback or My Best Fiend?
- **Đáp án chuẩn**: `['The Devil Came on Horseback']` | **Dự đoán**: `unknown` (F1=0.00)
- **Gold docs**: `['The Devil Came on Horseback', 'My Best Fiend']` | **Context docs**: `['The Devil Came on Horseback', 'My Best Fiend', 'Jane I. Wells', '3 Generations (nonprofit)', 'Brian Steidle']`

### 18. `5a8fa2955542992414482b11` — **generation_or_hallucination** (Truy hồi đủ bằng chứng (evidence_all = 1) nhưng LLM trả lời sai / ảo giác)
- **Câu hỏi**: Which film was directed by Wayne Coles-Janess, Tender Fictions or Bougainville – Our Island Our Fight?
- **Đáp án chuẩn**: `['Bougainville']` | **Dự đoán**: `Bougainville – Our Island Our Fight` (F1=0.29)
- **Gold docs**: `['Tender Fictions', 'Bougainville – Our Island Our Fight']` | **Context docs**: `['Bougainville – Our Island Our Fight', 'Tender Fictions', 'Wayne Coles-Janess', 'In the Shadow of the Palms', 'Rogue One']`

### 19. `5a8db348554299068b959dc2` — **generation_or_hallucination** (Truy hồi đủ bằng chứng (evidence_all = 1) nhưng LLM trả lời sai / ảo giác)
- **Câu hỏi**: What is the subsidiary of the record company who released "Love Incredible?"
- **Đáp án chuẩn**: `['Vivendi S.A.']` | **Dự đoán**: `Universal Music Group` (F1=0.00)
- **Gold docs**: `['Love Incredible', 'Interscope Records']` | **Context docs**: `['Love Incredible', 'Interscope Records', 'Hjärtats trakt', 'Motown', 'Incredible Connection']`

### 20. `5a88b3b4554299206df2b336` — **generation_or_hallucination** (Truy hồi đủ bằng chứng (evidence_all = 1) nhưng LLM trả lời sai / ảo giác)
- **Câu hỏi**: What type of art does The Consul and Arlecchino have in common?
- **Đáp án chuẩn**: `['music']` | **Dự đoán**: `Opera` (F1=0.00)
- **Gold docs**: `['The Consul', 'Arlecchino (opera)']` | **Context docs**: `['The Consul', 'Harlequin', 'Arlecchino (opera)', "Commedia dell'arte", 'Street art']`

## Phương pháp: `lightrag` (86/300 câu F1 < 0.5)

### 1. `5a8db348554299068b959dc2` — **generation_or_hallucination** (Truy hồi đủ bằng chứng (evidence_all = 1) nhưng LLM trả lời sai / ảo giác)
- **Câu hỏi**: What is the subsidiary of the record company who released "Love Incredible?"
- **Đáp án chuẩn**: `['Vivendi S.A.']` | **Dự đoán**: `Universal Music Group` (F1=0.00)
- **Gold docs**: `['Love Incredible', 'Interscope Records']` | **Context docs**: `['Love Incredible', 'Interscope Records', 'Crazy Love (Michael Bublé album)', 'Incredible Connection', 'American Record Corporation', 'Crazy Love (Poco song)', 'Sargent House', 'Crazy Love Tour', 'This Crazy Love', 'Brian Karscig', 'Come On (Earl King song)', 'Hjärtats trakt', 'Gallo Record Company', 'Dream (Michael Bublé album)', "Haven't Met You Yet"]`

### 2. `5a78d38455429970f5fffd94` — **constraint_or_hop_omission** (Bỏ sót điều kiện / thiếu bước suy luận (0 < evidence_recall < 1))
- **Câu hỏi**: Who is one other client that is represented by the same person that also represents a barrister at Doughty Street Chambers?
- **Đáp án chuẩn**: `['Angelina Jolie']` | **Dự đoán**: `Yulia Tymoshenko` (F1=0.00)
- **Gold docs**: `['Justin Smith (milliner)', 'Amal Clooney']` | **Context docs**: `['Doughty Street Chambers', 'Doughty Street', 'Edward Fitzgerald (barrister)', 'Amal Clooney', 'Doreen Ketchens', 'Shahram Taghavi', '18 Doughty Street', 'Pupil master', 'Mónica Feria Tinta', 'Guglielmo Verdirame', '2002 Commonwealth Games', 'Odoacer', 'The Agents (English band)', 'Literary agent']`

### 3. `5ac09d265542992a796ded39` — **constraint_or_hop_omission** (Bỏ sót điều kiện / thiếu bước suy luận (0 < evidence_recall < 1))
- **Câu hỏi**: Erving Goffman was cited as higher than a literary critic on which guide?
- **Đáp án chuẩn**: `['The Times Higher Education Guide']` | **Dự đoán**: `unknown` (F1=0.00)
- **Gold docs**: `['Erving Goffman', 'Michel Foucault']` | **Context docs**: `['Erving Goffman', 'The Presentation of Self in Everyday Life', 'Goffman (disambiguation)', 'Dramaturgy (sociology)', 'Impression management', 'George Mills (novel)', 'Philip K. Dick Award', 'Review', 'David Letterman', "Ryan's Gig Guide", 'Kevin D. Williamson', 'Ray Birdwhistell', 'Deterrence (film)', 'Identity Performance', 'Jerry Beck', 'Identity management theory', 'Total institution']`

### 4. `5a80e468554299260e20a1a9` — **generation_or_hallucination** (Truy hồi đủ bằng chứng (evidence_all = 1) nhưng LLM trả lời sai / ảo giác)
- **Câu hỏi**: Was Suzanne Chun Oakland a member of the upper of lower chamber of the Hawaii State Legislature?
- **Đáp án chuẩn**: `['lower chamber']` | **Dự đoán**: `Both` (F1=0.00)
- **Gold docs**: `['Suzanne Chun Oakland', 'Hawaii Senate']` | **Context docs**: `['Suzanne Chun Oakland', 'Hawaii Senate', 'Hawaii State Legislature', 'Hawaii State Capitol', 'Oregon Territorial Legislature', 'Reef Hawaiian Pro', 'Susan Combs', 'New Jersey Japanese School', 'List of First Ladies of the United States', 'Courthouse Place', 'Monica Lynn', 'Sexual Life', 'Toys in the Attic (2009 film)']`

### 5. `5ab3c270554299233954ff9e` — **generation_or_hallucination** (Truy hồi đủ bằng chứng (evidence_all = 1) nhưng LLM trả lời sai / ảo giác)
- **Câu hỏi**: Midland F1 Racing was a racing team that, in 2007, competed under what name for sponsorship reasons?
- **Đáp án chuẩn**: `['Spyker F1']` | **Dự đoán**: `unknown` (F1=0.00)
- **Gold docs**: `['Midland F1 Racing', 'Spyker F1']` | **Context docs**: `['Spyker F1', 'Midland F1 Racing', 'Marussia F1', 'Spyker F8-VII', '2001–02 Volvo Ocean Race', '2017 China Touring Car Championship', 'F1 2000 (video game)', '2013–14 Midlands football leagues (levels 9–10)', '2012–13 Midlands football leagues (levels 9–10)', 'Underdog (film)', '2005 Chinese Grand Prix']`

### 6. `5adfc06d55429906c02daa2a` — **generation_or_hallucination** (Truy hồi đủ bằng chứng (evidence_all = 1) nhưng LLM trả lời sai / ảo giác)
- **Câu hỏi**: What is the name of the largest shipping facility in the Northeastern United States, where the Boston Red Socks play?
- **Đáp án chuẩn**: `['Port of Boston']` | **Dự đoán**: `unknown` (F1=0.00)
- **Gold docs**: `['Congress Street Grounds', 'Boston Harbor']` | **Context docs**: `['Boston Harbor', 'Impression management', 'Greater Boston', 'Running (Evermore song)', 'New Bedford Bay Sox', 'Louis Smith (gymnast)', 'Braves Field', '2005 Chinese Grand Prix', 'Newark Bay', 'The Sports Museum', 'Congress Street Grounds', 'LSO (company)']`

### 7. `5adf3c155542993a75d2643a` — **generation_or_hallucination** (Truy hồi đủ bằng chứng (evidence_all = 1) nhưng LLM trả lời sai / ảo giác)
- **Câu hỏi**: What is the given name of the character depicted as Juliet Hulme in Heavenly Creatures?
- **Đáp án chuẩn**: `['Anne Perry']` | **Dự đoán**: `Kate Winslet` (F1=0.00)
- **Gold docs**: `['Heavenly Creatures', 'Anne Perry']` | **Context docs**: `['Heavenly Creatures', 'Kate Winslet filmography', 'Lisa the Drama Queen', 'Catsmeat Potter-Pirbright', 'Anne Perry', 'Parker–Hulme murder case', 'Peter Elliott (actor)', 'Peter Jackson', 'Mazengarb Report', 'Homer Simpson', 'A Christmas Carol (2009 film)', 'Nick Carter and Red Club', 'Get a Horse!']`

### 8. `5ade636255429939a52fe896` — **generation_or_hallucination** (Truy hồi đủ bằng chứng (evidence_all = 1) nhưng LLM trả lời sai / ảo giác)
- **Câu hỏi**: Kresy, which roughly was a part of the land beyond the so-called Curson Line, was drawn for what reason?
- **Đáp án chuẩn**: `['demarcation line between the newly emerging states, the Second Polish Republic, and the Soviet Union']` | **Dự đoán**: `To serve as a diplomatic basis for the future border agreement.` (F1=0.00)
- **Gold docs**: `['Kresy', 'Curzon Line']` | **Context docs**: `['Kresy', 'Curzon Line', 'Serbia in the Balkan Wars', 'Treaties of Reichenbach (1813)', 'Province of New Jersey', 'History of the New Jersey State Constitution', 'Flight and expulsion of Germans (1944–50)', 'Russian Protective Corps', 'Long Island Electric Railway']`

### 9. `5ac2659b55429963665199a1` — **constraint_or_hop_omission** (Bỏ sót điều kiện / thiếu bước suy luận (0 < evidence_recall < 1))
- **Câu hỏi**: How many laps did Harry Prowell run during the 10,000 metres race at the 1967 Pan American Games?
- **Đáp án chuẩn**: `['25 laps']` | **Dự đoán**: `unknown` (F1=0.00)
- **Gold docs**: `['Harry Prowell', '10,000 metres']` | **Context docs**: `['Harry Prowell', 'Dave Bailey (athlete)', 'Brian MacLaren', '1500 metres', 'Nora Rocha', 'Ross MacKenzie (athlete)', 'Ten Guitars', '2011 Pan American Games', 'Sanna Abubkheet', 'Rossana de los Ríos']`

### 10. `5ac3090d5542990b17b154fc` — **wrong_distractor** (Truy hồi nhầm tài liệu nhiễu (không có tài liệu vàng))
- **Câu hỏi**: Operalia, The World Opera Competition helped launch the career of an operatic soprano of what nationality?
- **Đáp án chuẩn**: `['Bulgarian']` | **Dự đoán**: `American` (F1=0.00)
- **Gold docs**: `['Operalia, The World Opera Competition', 'Sonya Yoncheva']` | **Context docs**: `['Smiley (alligator)', 'Andrea Carroll (soprano)', 'Écarté', 'Liao Changyong', 'John Bowman (pioneer)', 'Guanqun Yu', 'Dave Bailey (athlete)', 'Maria Katzarava', 'Contraband (2012 film)', "St. John's Regional Medical Center (California)", 'Flight and expulsion of Germans (1944–50)', 'The Simpsons (season 28)', 'New York State Route 108', '34th Street (IRT Ninth Avenue Line)', '1965 Carmel mid-air collision', 'San Marco programme']`

### 11. `5a8af1e255429950cd6afc28` — **constraint_or_hop_omission** (Bỏ sót điều kiện / thiếu bước suy luận (0 < evidence_recall < 1))
- **Câu hỏi**: Who is the English Professional Footballer that is the niece of a former footballer born in the same place as where he plays? 
- **Đáp án chuẩn**: `['Trent Alexander-Arnold']` | **Dự đoán**: `unknown` (F1=0.00)
- **Gold docs**: `['John Alexander (footballer, born 1955)', 'Trent Alexander-Arnold']` | **Context docs**: `['Nick Powell', 'Trent Alexander-Arnold', 'EFL Cup', 'Ernest Piggott', 'Namath: From Beaver Falls to Broadway', 'South Liverpool F.C.', 'Conjoined Fetus Lady', 'Parker–Hulme murder case', 'Grampa Simpson', 'India (given name)', 'RaVaughn', 'Heavenly Creatures', '2013–14 Midlands football leagues (levels 9–10)', '2012–13 Midlands football leagues (levels 9–10)', 'Kaydean', 'Miles Barne (politician born 1718)', 'Lippo Hertzka']`

### 12. `5a72af155542992359bc316c` — **constraint_or_hop_omission** (Bỏ sót điều kiện / thiếu bước suy luận (0 < evidence_recall < 1))
- **Câu hỏi**: What movie included Robin Williams along with Joshua Aaron Charles, set in 1959 at a Vermont boarding school?
- **Đáp án chuẩn**: `['Dead Poets Society']` | **Dự đoán**: `unknown` (F1=0.00)
- **Gold docs**: `['Josh Charles', 'Dead Poets Society']` | **Context docs**: `['Dead Poets Society', 'A Christmas Carol (2009 film)', 'West Side Story (film)', 'Remember the Titans', 'Everest (2015 film)', 'The Country Girl (1954 film)', 'Unglassed Windows Cast a Terrible Reflection', 'Home on the Range (2004 film)', 'Trio (film)', 'Janet Williams (soprano)', 'Homer Simpson', 'Kathryn Bigelow', 'Anna Nechaeva', 'Jane Wodening', 'License to Wed']`

### 13. `5adf043b5542993a75d263d4` — **generation_or_hallucination** (Truy hồi đủ bằng chứng (evidence_all = 1) nhưng LLM trả lời sai / ảo giác)
- **Câu hỏi**: Which American cable news and talk radio host was the former GOP representative
- **Đáp án chuẩn**: `['Charles Joseph']` | **Dự đoán**: `Joe Scarborough` (F1=0.00)
- **Gold docs**: `['Morning Joe', 'Joe Scarborough']` | **Context docs**: `['Joe Scarborough', 'Sean Hannity', 'Ronn Owens', 'Morning Joe', 'David Letterman', 'Talk radio', 'Big Wilson', 'Mike Hogan (sportscaster)', 'George H. W. Bush', 'Charles C. W. Cooke', 'Reagan Democrat', 'Radio personality', 'Gerald Ford', 'History of the United States Republican Party', 'Henry Smith Lane', 'Susan Combs']`

### 14. `5a8141cc55429938b6142316` — **generation_or_hallucination** (Truy hồi đủ bằng chứng (evidence_all = 1) nhưng LLM trả lời sai / ảo giác)
- **Câu hỏi**: Are both Cynthia Mort and George Archainbaud American?
- **Đáp án chuẩn**: `['yes']` | **Dự đoán**: `No` (F1=0.00)
- **Gold docs**: `['Cynthia Mort', 'George Archainbaud']` | **Context docs**: `['George Archainbaud', 'Ulrich Walter', 'Cynthia Mort', 'Wayne Coles-Janess', 'Alias French Gertie', 'Tom Trana', 'Armand Castelmary', 'Flying with Music', 'Shooting Straight', 'Thrill of a Lifetime (film)', 'Thomaz Koch', 'Americana Manhasset', 'Marcus Birro', 'The Big Brain', 'Andrew Benjamin', 'Timeline of Mary Wollstonecraft', 'Field marshal', 'Cacareco', 'Siegmar Ohlemann', 'Equatorial Guinea at the 2016 Summer Olympics', 'Bruno Soares', 'The Nation Blue', 'Marsh deer', 'Arthur Roberts (editor)', 'Hoppy Serves a Writ', 'Campus Confessions', 'Turkey Open', 'Fiorella Bonicelli', 'Khartoum International']`

### 15. `5ab90fdd55429916710eb0fc` — **generation_or_hallucination** (Truy hồi đủ bằng chứng (evidence_all = 1) nhưng LLM trả lời sai / ảo giác)
- **Câu hỏi**: Wheelock Whitney is just one member of the Whitney Family. Where did this American family originate from?
- **Đáp án chuẩn**: `['London, England']` | **Dự đoán**: `Watertown, Massachusetts` (F1=0.00)
- **Gold docs**: `['Wheelock Whitney', 'Whitney family']` | **Context docs**: `['Whitney family', 'Wheelock Whitney', 'John Hay Whitney', 'Gertrude Vanderbilt Whitney', 'Charles Andrew Whitney', 'James Scollay Whitney', 'Harry Payne Whitney', 'Manhasset Stable', 'Greentree Stable', 'Roscoe Channing', "Charlie O'Connell (roller derby)", 'Outer barrier', 'Grand Central Parkway', 'Range Life (song)', 'Ronn Owens', 'Skip Bolen', 'Jeff Ragsdale', 'James Chinlund', 'Michael Crawford', 'Andrew Lippa', 'Sheila Levine Is Dead and Living in New York', 'Nancy Northup', 'Bob Hope Airport', 'Stamp Act Congress', 'Dan Ouellette', 'Fred Hersch', '1950s in jazz', 'Abraham M. Radcliffe', 'Petroleum Building (Midland)', '1 New York Plaza', '90 West Street', 'Transportation Building', 'Woolworth Building', 'Armand Castelmary', 'ALM Flight 980', 'US Airways Flight 1549', 'Cornerstone (agency)', 'Fader Label', 'The Fader', 'MiMA (building)', '245 Park Avenue', '383 Madison Avenue', '270 Park Avenue', '655 Park Avenue', 'Metropolitan Life Insurance Company Tower', 'Hedden Construction Company', 'Flatiron Building', 'Lyceum Theatre (Park Avenue South)', 'Metropolitan Life North Building', 'Jerry Beck', 'Robin Wilson (eco-designer)', 'Subatomic Sound System', 'Big Wilson', 'The American Mercury', 'Benjamin Franklin Reinhart', 'Mario Martinez (painter)', 'Genpact', 'St. John Cemetery (Queens)', 'Hyde Park Railroad Station', 'Pennsylvania Canal (Delaware Division)', 'One Way (film)', 'Jon Spencer Blues Explosion', 'Heavy Trash', 'String Quartet No. 6 (Bartók)']`

### 16. `5a84b5975542991dd0999da3` — **constraint_or_hop_omission** (Bỏ sót điều kiện / thiếu bước suy luận (0 < evidence_recall < 1))
- **Câu hỏi**: In what ecclesiastical province is Stephen Conway currently part of?
- **Đáp án chuẩn**: `['Province of Canterbury']` | **Dự đoán**: `unknown` (F1=0.00)
- **Gold docs**: `['Bishop of Ely', 'Diocese of Salisbury']` | **Context docs**: `['Bishop of Ely', 'Roman Catholic Ecclesiastical Province of Miami', 'Ecclesiastical Province of Ontario', 'Ecclesiastical province', 'Ecclesiastical Province of Freiburg', 'National Advancement Party of Canada', 'Roman Catholic Archdiocese of Bamenda', 'Roman Catholic Diocese of Kottapuram', "I'm in Love with a Church Girl", 'Richie Furay', 'James Garner filmography', 'John Wick: Chapter 2', 'Rogue One', 'Alan Tudyk', 'Frenemies (film)']`

### 17. `5ab5f75e554299637185c64b` — **generation_or_hallucination** (Truy hồi đủ bằng chứng (evidence_all = 1) nhưng LLM trả lời sai / ảo giác)
- **Câu hỏi**: What is both Grimaldi's Pizzeria and Papa Gino's primary menu item?
- **Đáp án chuẩn**: `['pizzas']` | **Dự đoán**: `Pizza` (F1=0.00)
- **Gold docs**: `["Grimaldi's Pizzeria", "Papa Gino's"]` | **Context docs**: `["Grimaldi's Pizzeria", "Papa Gino's", "Gino's Pizza and Spaghetti", "Gino's East", "Gino's Hamburgers", "LaRosa's Pizzeria", "Papa Murphy's", "Tudor's Biscuit World", 'Whopperito', 'Combination meal', 'Accelerator table', 'Menu extra', 'List of sesame seed dishes']`

### 18. `5a7633ad5542992db9473741` — **generation_or_hallucination** (Truy hồi đủ bằng chứng (evidence_all = 1) nhưng LLM trả lời sai / ảo giác)
- **Câu hỏi**: Which was fought earlier in our nation's history, the Seven Days Battles or the Battle of Manila?
- **Đáp án chuẩn**: `['The Seven Days Battles']` | **Dự đoán**: `Battle of Manila (1574)` (F1=0.00)
- **Gold docs**: `['Seven Days Battles', 'Battle of Manila (1945)']` | **Context docs**: `['Battle of Manila (1945)', 'Battle of Manila (1898)', 'Seven Days Battles', 'Battle of Manila (1574)', 'Seven Days Confederate order of battle', 'Battle of Bataan', 'Seven Days Union order of battle', 'Battle of Malvern Hill', "Battle of Gaines's Mill", 'Northern Virginia Campaign', 'Battle of Cross Keys', 'Battle of Port Republic', 'Battle of Gettysburg', 'Gettysburg (2011 film)']`

### 19. `5a8466a75542993344746108` — **generation_or_hallucination** (Truy hồi đủ bằng chứng (evidence_all = 1) nhưng LLM trả lời sai / ảo giác)
- **Câu hỏi**: What is the name of the so-called reform opera for Vienna that came before the one first performed in Vienna in the presence of Empress Maria Theresa?
- **Đáp án chuẩn**: `['"Alceste"']` | **Dự đoán**: `unknown` (F1=0.00)
- **Gold docs**: `['Paride ed Elena', 'Orfeo ed Euridice']` | **Context docs**: `['Orfeo ed Euridice', 'Paride ed Elena', 'Operetta (film)', 'Romolo ed Ersilia (Hasse)', 'Viennese Girls', 'Maria Theresa (film)', 'Gottlieb Muffat', 'Maria Theresa (disambiguation)', 'Maria Theresa thaler', 'Gently My Songs Entreat', 'Girl 6', 'Theresa Randle', 'Andrea Carroll (soprano)', 'These Old Broads']`

### 20. `5ac1a4ed5542994d76dcce90` — **constraint_or_hop_omission** (Bỏ sót điều kiện / thiếu bước suy luận (0 < evidence_recall < 1))
- **Câu hỏi**: Are William James and Bret Easton Ellis both screenwriters?
- **Đáp án chuẩn**: `['no']` | **Dự đoán**: `unknown` (F1=0.00)
- **Gold docs**: `['William James', 'Bret Easton Ellis']` | **Context docs**: `['Bret Easton Ellis', 'Imperial Bedrooms', 'The Informers', 'The Informers (2008 film)', 'Elmer Clifton', 'Unbreakable (film)', 'Patrick Bateman', 'Lunar Park', 'Blinding Edge Pictures', 'George Seaton', 'Raymond Carver bibliography', 'Junk Mail (book)', 'Paul Schrader', 'James Garner filmography', 'Josann McGibbon', 'The New Maverick', 'Rogue One', 'Cash McCall', 'Cynthia Mort', 'December (magazine)', "Where I'm Calling From", 'Short Cuts (film)', 'Little Things (short story)', 'Carol Sklenicka', 'Raymond Carver', 'Elephant (stories)', 'Camden College (fictional college)', 'Melbourne Underground Film Festival']`

## Phương pháp: `lightrag_global` (185/300 câu F1 < 0.5)

### 1. `5abd0097554299700f9d7956` — **constraint_or_hop_omission** (Bỏ sót điều kiện / thiếu bước suy luận (0 < evidence_recall < 1))
- **Câu hỏi**: What is the scentific name of the butterfly that is widespread in the seventh-largest country in the world?
- **Đáp án chuẩn**: `['I. helicon']` | **Dự đoán**: `unknown` (F1=0.00)
- **Gold docs**: `['Ionolyce', 'Geography of India']` | **Context docs**: `['Butterfly (Mariah Carey song)', 'Actaea elata', 'Ionolyce', 'Moose', 'Psychopsis', 'Actaea arizonica', 'Xanthosoma', 'Noelle Bassi', 'Ajuga', 'Colocasia', 'Isatis', 'Black tern', 'Caladium']`

### 2. `5a794f8155429970f5fffe95` — **wrong_distractor** (Truy hồi nhầm tài liệu nhiễu (không có tài liệu vàng))
- **Câu hỏi**: Who was born first, Martin Degville or Richie Furay?
- **Đáp án chuẩn**: `['"Richie" Furay']` | **Dự đoán**: `unknown` (F1=0.00)
- **Gold docs**: `['Martin Degville', 'Richie Furay']` | **Context docs**: `['Michel Foucault', 'The Presentation of Self in Everyday Life', 'Erving Goffman', 'Élan vital', 'Dramaturgy (sociology)', 'Melania Trump', 'List of Lab Rats characters', 'Ray Birdwhistell', 'Impression management', 'Eric III of Denmark', 'Louisa Adams', 'Maria Redaelli', 'Introduction to Metaphysics (Bergson)']`

### 3. `5ac18b585542994ab5c67d76` — **wrong_distractor** (Truy hồi nhầm tài liệu nhiễu (không có tài liệu vàng))
- **Câu hỏi**: What actor played the male lead in a teen comedy about a high school nerd directed by Steve Rash? 
- **Đáp án chuẩn**: `['Patrick Dempsey']` | **Dự đoán**: `unknown` (F1=0.00)
- **Gold docs**: `['Steve Rash', "Can't Buy Me Love (film)"]` | **Context docs**: `['The Doom Generation', 'The Notebook', 'Brendan Grace', 'Keanu Reeves', 'The Night Before (1988 film)', 'About a Boy (film)', 'Hearts of Youth', 'Point Break', 'Frenemies (film)', 'Kenny Ortega', 'Girl 6', 'Us (film)', 'A Christmas Carol (2009 film)', 'Dean Winchester', 'Emancipation (Prince album)', 'Theresa Randle', "Mickey's Christmas Carol", 'Mr. Fezziwig', 'Scrooge (1951 film)', 'Scrooge (1913 film)', 'A Christmas Carol', 'Scrooge (1935 film)', 'Ebenezer (film)']`

### 4. `5a7dedef5542995f4f40231a` — **wrong_distractor** (Truy hồi nhầm tài liệu nhiễu (không có tài liệu vàng))
- **Câu hỏi**: Which English actor, comedian and singer is featured in Chalk and Cheese?
- **Đáp án chuẩn**: `['Michael Patrick Smith']` | **Dự đoán**: `unknown` (F1=0.00)
- **Gold docs**: `['Chalk and Cheese', 'Michael Crawford']` | **Context docs**: `['Ken Barrie', 'Alan Young', 'John Altman (actor)', 'Badly Drawn Boy', 'Geoffrey Rush', 'Scar (Disney)', 'Jimmy Bryant (singer)', 'Scrooge (1935 film)', 'A Christmas Carol (2009 film)', 'Scrooge (1951 film)', 'Badly Drawn Boy discography', 'The Hour of Bewilderbeast', 'Mister Buddwing', 'Flying with Music', 'Ebenezer (film)']`

### 5. `5a729fa15542994cef4bc397` — **constraint_or_hop_omission** (Bỏ sót điều kiện / thiếu bước suy luận (0 < evidence_recall < 1))
- **Câu hỏi**: Which movie came out first, "Bambi" or "Underdog"?
- **Đáp án chuẩn**: `['Bambi']` | **Dự đoán**: `unknown` (F1=0.00)
- **Gold docs**: `['Underdog (film)', 'Bambi']` | **Context docs**: `['Bambi', 'Frankie Darro', 'Pinocchio (1940 film)', 'Home on the Range (2004 film)', 'Love Me Tender (film)', 'Viruddh... Family Comes First', 'Contraband (2012 film)', 'The King and I (1956 film)', 'The Newcomer in The Cabbage', "Bab's Burglar", 'Greek Fire (band)', 'Operetta (film)', 'Viennese Girls', 'Nick Carter va tout casser', 'Milan (2004 film)', 'Mirage (1965 film)', 'Reaching for the Moon (1917 film)']`

### 6. `5a84b5975542991dd0999da3` — **wrong_distractor** (Truy hồi nhầm tài liệu nhiễu (không có tài liệu vàng))
- **Câu hỏi**: In what ecclesiastical province is Stephen Conway currently part of?
- **Đáp án chuẩn**: `['Province of Canterbury']` | **Dự đoán**: `unknown` (F1=0.00)
- **Gold docs**: `['Bishop of Ely', 'Diocese of Salisbury']` | **Context docs**: `['Roman Catholic Ecclesiastical Province of Miami', 'Ecclesiastical Province of Ontario', 'Ecclesiastical province', 'Ecclesiastical Province of Freiburg', 'Roman Catholic Archdiocese of Bamenda', 'Roman Catholic Diocese of Kottapuram', 'Creed (band)', 'Lake Osborne', "Tudor's Biscuit World", 'Lake Worth Inlet']`

### 7. `5adfc06d55429906c02daa2a` — **generation_or_hallucination** (Truy hồi đủ bằng chứng (evidence_all = 1) nhưng LLM trả lời sai / ảo giác)
- **Câu hỏi**: What is the name of the largest shipping facility in the Northeastern United States, where the Boston Red Socks play?
- **Đáp án chuẩn**: `['Port of Boston']` | **Dự đoán**: `unknown` (F1=0.00)
- **Gold docs**: `['Congress Street Grounds', 'Boston Harbor']` | **Context docs**: `['Boston Harbor', 'Johnny Jack Nounes', 'Greater Boston', 'Braves Field', 'Newark Bay', 'The Sports Museum', 'Northern Transportation Company', 'Transportation in Boston', 'TD Garden', 'Congress Street Grounds', 'LSO (company)', 'HMHS Ebani', 'Eriogonum heracleoides', 'Eriogonum crosbyae', 'Transylvania (film)', 'Écarté', 'Minkus catalogue', 'Monashee Mountains', 'Fort Gibson', 'New York State Route 108', 'The Presentation of Self in Everyday Life', 'Zeitgeist (The Smashing Pumpkins album)', 'Homer to the Max', 'Girly Edition', 'Swear It Again', 'Contraband (2012 film)', 'List of heavy metal festivals', 'Atsushi Ogata', 'List of accolades received by WALL-E', 'Come Together', 'India (given name)', 'Lisa the Drama Queen', 'In the Shadow of the Palms', 'Anti-Nebraska movement', 'Henry Smith Lane', 'Parallel 36°30′ north', 'Dred Scott', 'Arthur Cherep-Spiridovich', 'Snowkiting', 'Bromley Mountain', 'Max Ophüls', 'Flight and expulsion of Germans (1944–50)', 'Polar bear plunge', 'Arturo (polar bear)', '3:10 to Yuma (2007 film)', 'Mohammed Kahn', 'Battle of Kuwait International Airport', 'San Marco programme', 'Smiley (alligator)', 'Tufts University', 'Ferry Cross the Mersey', 'Niu Jingyi', 'Andy Finch', 'The Man Who Knew Too Much (book)', "Papa Murphy's", 'Pension administration in the United States', 'Andrew Benjamin', 'Boeing Plant 2', 'Province of New York', 'Dwight D. Eisenhower', 'Lelio Marino', 'Dismal Swamp Canal', 'Dismal Swamp State Park', 'Great Dismal Swamp National Wildlife Refuge', 'Wheeling Island', 'Silver Circle (film)', 'Saint Nicholas Day', 'Actaea arizonica', 'Presidency of Ronald Reagan', 'First inauguration of Ronald Reagan', 'Reagan Democrat', 'George H. W. Bush', 'Almanac of American Philanthropy', 'Otto Struve', 'The Husbands', 'Gerald Ford', '34th Street (IRT Ninth Avenue Line)', 'Woolworth Building', 'Honda Accord', 'Eleventh Dream Day']`

### 8. `5a8781b65542993e715abf8f` — **wrong_distractor** (Truy hồi nhầm tài liệu nhiễu (không có tài liệu vàng))
- **Câu hỏi**: Are David O. Russell and Tony Gatlif from the same country?
- **Đáp án chuẩn**: `['no']` | **Dự đoán**: `unknown` (F1=0.00)
- **Gold docs**: `['David O. Russell', 'Tony Gatlif']` | **Context docs**: `['Exils', 'Ulrich Walter', 'First Life (TV series)', 'Thomaz Koch', 'Vladimir Danilevich', 'Bruno Soares', 'Tom Trana', 'Gareth Evans (director)', 'The Roy Files', 'Whitney family', 'Marcus Birro', 'Nora Rocha', 'Diederik Simon', 'Simon Aspelin', 'Joris Keizer', 'Henri Bergson', 'Field marshal', 'Cacareco', 'Siegmar Ohlemann', 'Equatorial Guinea at the 2016 Summer Olympics', 'The Nation Blue', 'Marsh deer', 'Turkey Open', 'Fiorella Bonicelli', 'Khartoum International', "Women's Nordic Football Championship", 'Löjtnant', 'House of Oldenburg', 'Snowkiting', '2001–02 Volvo Ocean Race', 'Demons (band)', 'Volvo Halifax Assembly', 'Chaka Seisay', 'Spettekaka', 'Scanian dialect']`

### 9. `5abf2e605542993fe9a41de4` — **constraint_or_hop_omission** (Bỏ sót điều kiện / thiếu bước suy luận (0 < evidence_recall < 1))
- **Câu hỏi**: In between Atsushi Ogata and Ralph Smart who graduated from Harvard College?
- **Đáp án chuẩn**: `['Atsushi Ogata']` | **Dự đoán**: `unknown` (F1=0.00)
- **Gold docs**: `['Atsushi Ogata', 'Ralph Smart']` | **Context docs**: `['Atsushi Ogata', 'Charlie Albright', 'Samuel Eliot Morison', 'Camden College (fictional college)', 'Omid Safi', 'Richard Appel', 'Dee Hibbert-Jones', 'Radcliffe College', 'Samuel Cooper (clergyman)']`

### 10. `5a8db348554299068b959dc2` — **constraint_or_hop_omission** (Bỏ sót điều kiện / thiếu bước suy luận (0 < evidence_recall < 1))
- **Câu hỏi**: What is the subsidiary of the record company who released "Love Incredible?"
- **Đáp án chuẩn**: `['Vivendi S.A.']` | **Dự đoán**: `unknown` (F1=0.00)
- **Gold docs**: `['Love Incredible', 'Interscope Records']` | **Context docs**: `['Interscope Records', 'Incredible Connection', 'American Record Corporation', 'Sargent House', 'Brian Karscig', 'Gallo Record Company', 'Cardiant', 'Greatest Hits (Billy Idol album)', 'The Aeroplane Flies High', 'Inamorata (album)', 'Come On (Earl King song)', 'Hjärtats trakt', 'Willi Forst', 'Audit in Progress', 'John Reis', "Swingin' Down Yonder"]`

### 11. `5ac2a3c7554299218029dadb` — **generation_or_hallucination** (Truy hồi đủ bằng chứng (evidence_all = 1) nhưng LLM trả lời sai / ảo giác)
- **Câu hỏi**: Which genus has more species in it, Othonna or Stangeria?
- **Đáp án chuẩn**: `['Othonna']` | **Dự đoán**: `unknown` (F1=0.00)
- **Gold docs**: `['Othonna', 'Stangeria']` | **Context docs**: `['Othonna', 'Stangeria', 'Stangeriaceae', 'Othonna capensis', 'Psychopsis', 'Xanthosoma', 'Ajuga', 'Colocasia', 'Crepis', 'Eriogonum', 'Eriogonum heracleoides', 'Cupressus', 'Marsilea', 'Marsileaceae', 'Isatis', 'Abrus', 'Apodemia mormo', 'Cedrol']`

### 12. `5a838eba5542992ef85e22fe` — **wrong_distractor** (Truy hồi nhầm tài liệu nhiễu (không có tài liệu vàng))
- **Câu hỏi**: Which documentary film was released first Tar Creek or Volcanic Sprint?
- **Đáp án chuẩn**: `['Volcanic Sprint']` | **Dự đoán**: `unknown` (F1=0.00)
- **Gold docs**: `['Tar Creek (film)', 'Volcanic Sprint']` | **Context docs**: `["If God Is Willing and da Creek Don't Rise (film)", 'Christopher McLeod', 'The Coconut Revolution', 'Dana Brown', 'The End of Suburbia', 'Chicken Ranch (film)', 'Tender Fictions', 'Jane I. Wells', 'Danny Boyle', 'The Devil Came on Horseback', 'Foo Fighters: Back and Forth', 'Economy of Assam', 'Namath: From Beaver Falls to Broadway', 'Micom Film and TV Productions', 'Dee Hibbert-Jones', 'Last Day of Freedom']`

### 13. `5ae612f3554299546bf83065` — **wrong_distractor** (Truy hồi nhầm tài liệu nhiễu (không có tài liệu vàng))
- **Câu hỏi**: Which musician who first became famous in the late 1960s and early 1970s is Inner Secrets  the ninth studio album by
- **Đáp án chuẩn**: `['Carlos Santana']` | **Dự đoán**: `unknown` (F1=0.00)
- **Gold docs**: `['Inner Secrets', 'Carlos Santana']` | **Context docs**: `['Dean Martin', 'Dean Martin Sings', 'James M. Ingram', 'Synth-pop', 'Joey Bishop', 'Makoto Koshinaka', 'Travis Barker discography', 'Richie Furay', 'Last Time Around', 'Crazy Love (Michael Bublé album)', 'Emancipation (Prince album)', 'Dream (Michael Bublé album)', '+44 discography', 'Radio Blast', 'A Cambio de Que', 'Flying with Music', 'The Idols with Sid Vicious', 'Devil Came to Me (Dover song)', "Swingin' Down Yonder", 'Richard Cheese', 'For You (Ricky Nelson song)']`

### 14. `5ac079e9554299294b218fff` — **wrong_distractor** (Truy hồi nhầm tài liệu nhiễu (không có tài liệu vàng))
- **Câu hỏi**: What organization does Rosyth Dockyard and Queen Elizabeth-class aircraft carrier have in common?
- **Đáp án chuẩn**: `['Navy']` | **Dự đoán**: `unknown` (F1=0.00)
- **Gold docs**: `['Rosyth Dockyard', 'Queen Elizabeth-class aircraft carrier']` | **Context docs**: `['Goliath (Rosyth)', 'Robin Chase', 'Charter colony', 'The Entity', 'Marjorie Scardino', 'Doris Bither case', 'Daryl Hall', 'Codename: Kids Next Door', "One O'Clock Jump", 'Common Hope', 'List of word board games', 'Open information extraction', 'Timeline of Mary Wollstonecraft', 'List of major opera composers', 'New Rochelle Walk of Fame', 'Chao (Sonic)', 'Identity Performance', 'Isabel de los Ángeles Ruano']`

### 15. `5ae39fb85542990afbd1e197` — **wrong_distractor** (Truy hồi nhầm tài liệu nhiễu (không có tài liệu vàng))
- **Câu hỏi**: Do both Changle District and Longkou face water?
- **Đáp án chuẩn**: `['yes']` | **Dự đoán**: `unknown` (F1=0.00)
- **Gold docs**: `['Longkou', 'Changle District']` | **Context docs**: `['Water Forest (Xinghua)', 'Dafeng District', "Be'er Sheva fringe-fingered lizard", 'Xinghua High School', 'Actaea elata', 'Outer barrier', 'Tufts University', 'Chushui Experimental School', 'Niolamia', 'Lake Osborne', 'Whitewater River (Great Miami River)', 'Parallel 36°30′ north', 'Whitney family', 'Dismal Swamp Canal', 'U.S. Route 80', 'Spanish River Boulevard', 'Lake Worth Inlet', 'Lake Worth Lagoon', 'South Lake Worth Inlet', 'List of companies of Angola', 'Angola']`

### 16. `5ab9d6ef5542994dbf01985b` — **wrong_distractor** (Truy hồi nhầm tài liệu nhiễu (không có tài liệu vàng))
- **Câu hỏi**: What country of origin does  Dana Ivey and Two Weeks Notice have in common?
- **Đáp án chuẩn**: `['American']` | **Dự đoán**: `unknown` (F1=0.00)
- **Gold docs**: `['Dana Ivey', 'Two Weeks Notice']` | **Context docs**: `['Ven Conmigo (song)', 'Late-night talk show', 'Inkwell (band)', 'Thomaz Koch', 'Dana (surname)', 'Blue Origin', 'India (given name)', 'Latcho Drom', 'Dan Bejar', 'Collective Soul', 'HSBC', 'Common Hope', 'Whitney family', "Swingin' Down Yonder", 'Synth-pop', 'The Assassin (2015 film)', 'Leader Trucks', 'Bank of Canton', 'HSBC lions', 'Bank Street (Hong Kong)', 'Luxify', 'New immigrants in Hong Kong']`

### 17. `5a7a9b9a5542990198eaf160` — **wrong_distractor** (Truy hồi nhầm tài liệu nhiễu (không có tài liệu vàng))
- **Câu hỏi**: When was the Chinese American electronic musician and singer who collaborated on the album I Remember born?
- **Đáp án chuẩn**: `['1989']` | **Dự đoán**: `unknown` (F1=0.00)
- **Gold docs**: `['I Remember (AlunaGeorge album)', 'Zhu (musician)']` | **Context docs**: `['Daron Malakian', 'Erdem Helvacıoğlu', 'Thomas Anders', 'Cyberpunk (album)', 'Vektroid', 'Billy Idol', 'Skylar Spence', 'Dann Hume', 'Kele Okereke', "Devil's Playground (album)", 'Electric Guitars', 'Bad Acid Trip', '+44 (band)', 'When Your Heart Stops Beating', 'These Hopeful Machines', 'Breaking Point (Digital Summer album)', 'Digital Summer', 'Haunted (Poe album)', 'Bear games', 'Sultan Ahmed Mosque', 'Laleli Mosque', 'Esma Sultan Mansion', 'Turkey Open', 'Church of St. Mary of the Spring (Istanbul)', 'Hagia Irene']`

### 18. `5a8408a9554299123d8c21d3` — **generation_or_hallucination** (Truy hồi đủ bằng chứng (evidence_all = 1) nhưng LLM trả lời sai / ảo giác)
- **Câu hỏi**: Which Canadian artist is credited with first coming up with the title of Various Positions?
- **Đáp án chuẩn**: `['Leonard Cohen']` | **Dự đoán**: `unknown` (F1=0.00)
- **Gold docs**: `['Various Positions (film)', 'Leonard Cohen']` | **Context docs**: `['Various Positions (film)', 'Various Positions Tour', 'Mabel May', 'Leonard Cohen', 'Marie-Josée Lord', 'The Famines (band)', 'Kaydean', 'Dan Bejar', 'Dream (Michael Bublé album)', 'National Advancement Party of Canada', 'Bambi Hall', 'Inkwell (band)']`

### 19. `5adc020a5542994650320c4c` — **wrong_distractor** (Truy hồi nhầm tài liệu nhiễu (không có tài liệu vàng))
- **Câu hỏi**: Are Jeff Ragsdale and Millard Webb both authors?
- **Đáp án chuẩn**: `['no']` | **Dự đoán**: `unknown` (F1=0.00)
- **Gold docs**: `['Jeff Ragsdale', 'Millard Webb']` | **Context docs**: `['Josann McGibbon', 'Melbourne Underground Film Festival', 'Robert Holdstock', 'Marge Piercy', 'Maurice Browne', "Merlin's Wood", 'Christopher Evans (author)', 'Erving Goffman', 'December (magazine)', 'Mike Mattison', 'Raymond Carver bibliography', 'The American Mercury', 'Identity management theory', 'Woman on the Edge of Time', 'Resurrecting the Champ', 'Robin Chase']`

### 20. `5add78bf5542992ae4cec57b` — **wrong_distractor** (Truy hồi nhầm tài liệu nhiễu (không có tài liệu vàng))
- **Câu hỏi**: In between Thomas Anders and Micky Dolenz, who was the a vocalist of the Monkees?
- **Đáp án chuẩn**: `['George Michael Dolenz']` | **Dự đoán**: `unknown` (F1=0.00)
- **Gold docs**: `['Thomas Anders', 'Micky Dolenz']` | **Context docs**: `['Myles Kennedy', 'Daron Malakian', 'Cosmic Dust (band)', 'List of songs recorded by Myles Kennedy', 'Myles Kennedy discography', 'Stephan Jenkins', 'The Dead Milkmen', 'Aaron Barrett', 'Duet All Night Long', 'Melvins', '3rd APAN Star Awards', 'Park So-yeon (singer)', 'Bad Acid Trip', 'The Shins', 'St. Beauty']`

## Phương pháp: `lightrag_local` (94/300 câu F1 < 0.5)

### 1. `5adff056554299603e4183cc` — **constraint_or_hop_omission** (Bỏ sót điều kiện / thiếu bước suy luận (0 < evidence_recall < 1))
- **Câu hỏi**: What year did The Chronicle of Philanthropy's publishing overlap with Antic?
- **Đáp án chuẩn**: `['1988']` | **Dự đoán**: `unknown` (F1=0.00)
- **Gold docs**: `['Antic (magazine)', 'The Chronicle of Philanthropy']` | **Context docs**: `['The Chronicle of Philanthropy', 'Almanac of American Philanthropy', 'Chronicle of the Market Prices', 'Ric Weiland', 'Nonprofit Marketplace Initiative', 'The Padlock', 'The Humane Society of the United States', 'Oliveira Lima Library', 'The Carp (opera)']`

### 2. `5ae346365542991a06ce9985` — **constraint_or_hop_omission** (Bỏ sót điều kiện / thiếu bước suy luận (0 < evidence_recall < 1))
- **Câu hỏi**: The vynil collectible Vinylmation are all shaped with the body of a cartoon character created by who ?
- **Đáp án chuẩn**: `['Walt Disney and Ub Iwerks']` | **Dự đoán**: `Disney` (F1=0.33)
- **Gold docs**: `['Vinylmation', 'Mickey Mouse']` | **Context docs**: `['Vinylmation', 'The Very Best of Billy Idol: Idolize Yourself', 'Billy Idol', 'Francis Tresham (game designer)', 'Cyberpunk (album)', 'Ross Winans', 'Giovanola', 'Ang Utol Kong Hoodlum', 'Idol Songs: 11 of the Best', "Devil's Playground (album)", 'Cradle of Love (Billy Idol song)', 'White Wedding (song)', 'Greatest Hits (Billy Idol album)', 'Billy Idol (album)']`

### 3. `5adfc06d55429906c02daa2a` — **constraint_or_hop_omission** (Bỏ sót điều kiện / thiếu bước suy luận (0 < evidence_recall < 1))
- **Câu hỏi**: What is the name of the largest shipping facility in the Northeastern United States, where the Boston Red Socks play?
- **Đáp án chuẩn**: `['Port of Boston']` | **Dự đoán**: `unknown` (F1=0.00)
- **Gold docs**: `['Congress Street Grounds', 'Boston Harbor']` | **Context docs**: `['New Bedford Bay Sox', 'Braves Field', 'The Sports Museum', 'Congress Street Grounds', 'Sports Legends Museum at Camden Yards', 'Western Canada Miners', 'Zach Bogosian', 'Courthouse Place', 'Impression management', 'Running (Evermore song)']`

### 4. `5a84cf175542992a431d1aa2` — **generation_or_hallucination** (Truy hồi đủ bằng chứng (evidence_all = 1) nhưng LLM trả lời sai / ảo giác)
- **Câu hỏi**: Which band has more constant members, Lilys or Ratatat?
- **Đáp án chuẩn**: `['Ratatat']` | **Dự đoán**: `Lilys` (F1=0.00)
- **Gold docs**: `['Lilys', 'Ratatat']` | **Context docs**: `['Lilys', 'Ratatat', 'Precollection', 'The Flowers of Romance (band)', 'Radford (band)', 'Holopaw', 'Gimlet (cocktail)', 'Homer Simpson', 'Bagoong terong', 'Home on the Range (2004 film)', 'Jackass Presents: Bad Grandpa']`

### 5. `5adc53f75542996e6852530a` — **generation_or_hallucination** (Truy hồi đủ bằng chứng (evidence_all = 1) nhưng LLM trả lời sai / ảo giác)
- **Câu hỏi**: Are both Cypress and Ajuga genera?
- **Đáp án chuẩn**: `['no']` | **Dự đoán**: `Yes` (F1=0.00)
- **Gold docs**: `['Cypress', 'Ajuga']` | **Context docs**: `['Ajuga', 'Cypress', 'Libocedrus', 'Ajugeae', 'Cupressus', 'Chrysanthemum japonense', 'Cypress-pine', 'Fokienia', 'Cedrol', 'Nagpur Orangers', 'Forest for the Trees']`

### 6. `5a7133565542994082a3e65c` — **wrong_distractor** (Truy hồi nhầm tài liệu nhiễu (không có tài liệu vàng))
- **Câu hỏi**: What Kentucky county has a population of 60,316 and features the Lake Louisvilla neighborhood?
- **Đáp án chuẩn**: `['Oldham County']` | **Dự đoán**: `unknown` (F1=0.00)
- **Gold docs**: `['Lake Louisvilla, Louisville', 'Oldham County, Kentucky']` | **Context docs**: `['KFC', 'Pennsylvania Canal (Delaware Division)', 'Nashville Terminal Subdivision', 'Whitewater Canal', 'San Gabriel River (Texas)', 'Lake Osborne', 'The Appaloosa', 'International Thomas Merton Society', 'Marie-Josée Lord']`

### 7. `5a72abb95542992359bc3162` — **constraint_or_hop_omission** (Bỏ sót điều kiện / thiếu bước suy luận (0 < evidence_recall < 1))
- **Câu hỏi**: Which film was not a 3D computer-animation Cars 3 or Smith!?
- **Đáp án chuẩn**: `['Smith!']` | **Dự đoán**: `Cars 3 (2009 film)` (F1=0.00)
- **Gold docs**: `['Smith!', 'Cars 3']` | **Context docs**: `['Cars 3', 'Cars 3 (2009 film)', 'Cars 3: Driven to Win', 'Lightning McQueen', 'Cheech Marin', 'Paul Newman', 'Cop Out (2010 film)', 'Ben Queen', 'Mater (Cars)', 'Home on the Range (2004 film)']`

### 8. `5ae2eda355429928c4239570` — **constraint_or_hop_omission** (Bỏ sót điều kiện / thiếu bước suy luận (0 < evidence_recall < 1))
- **Câu hỏi**: Who wrote the tragic play which also has a 1968 film with a soundtrack by Nino Rota?
- **Đáp án chuẩn**: `['William Shakespeare']` | **Dự đoán**: `unknown` (F1=0.00)
- **Gold docs**: `['Romeo and Juliet (1968 film soundtrack)', 'Romeo and Juliet (1968 film)']` | **Context docs**: `['Romeo and Juliet (1968 film soundtrack)', 'Il cappello di paglia di Firenze', 'The Godfather Part II (soundtrack)', 'The Godfather (soundtrack)', 'Night of the Living Dead', 'Robert Mulligan', '8½', 'Nick Carter and Red Club', 'Our Tune', 'Trasgredire', 'Dennis Fimple', 'Henny Koch', 'The Cold Nose', 'Amarcord Nino Rota']`

### 9. `5a8408a9554299123d8c21d3` — **constraint_or_hop_omission** (Bỏ sót điều kiện / thiếu bước suy luận (0 < evidence_recall < 1))
- **Câu hỏi**: Which Canadian artist is credited with first coming up with the title of Various Positions?
- **Đáp án chuẩn**: `['Leonard Cohen']` | **Dự đoán**: `unknown` (F1=0.00)
- **Gold docs**: `['Various Positions (film)', 'Leonard Cohen']` | **Context docs**: `['Various Positions (film)', 'Various Positions Tour', 'Kaydean', 'The New Tenant', 'Hoppy Serves a Writ', 'Radio personality', 'Mugihito', 'Impression management', 'The Private Eyes (1976 film)', 'Everest (2015 film)', 'SpongeBob SquarePants: Battle for Bikini Bottom']`

### 10. `5a79bed05542994bb9457053` — **generation_or_hallucination** (Truy hồi đủ bằng chứng (evidence_all = 1) nhưng LLM trả lời sai / ảo giác)
- **Câu hỏi**: Who is younger, Dan Bejar and Makoto Koshinaka?
- **Đáp án chuẩn**: `['Makoto, born July 15, 1980']` | **Dự đoán**: `Makoto Koshinaka` (F1=0.29)
- **Gold docs**: `['Dan Bejar', 'Makoto Koshinaka']` | **Context docs**: `['Dan Bejar', 'Makoto Koshinaka', 'Destroyer (band)', 'Danja (record producer)', 'Whiteout Conditions', 'Ideas for Songs', 'Mass Romantic', 'Frog Eyes', 'Bigtop Records']`

### 11. `5a86fde6554299211dda2b7f` — **generation_or_hallucination** (Truy hồi đủ bằng chứng (evidence_all = 1) nhưng LLM trả lời sai / ảo giác)
- **Câu hỏi**:  Pramod Bhasin was the former CEO of a company that provided what kind of services?
- **Đáp án chuẩn**: `['IT']` | **Dự đoán**: `business process management, services, and IT` (F1=0.29)
- **Gold docs**: `['Pramod Bhasin', 'Genpact']` | **Context docs**: `['Pramod Bhasin', 'Robin Chase', 'Genpact', 'Prem Ganapathy', 'Nalini Prava Deka', 'Bhabananda Deka', 'Jeff Tremaine', 'Vpered', 'Faridur Reza Sagar', 'Economy of Assam', 'Everest (2015 film)', 'Baltasar Kormákur', 'Contraband (2012 film)', 'Timeless (Jim Ankan Deka album)', 'Baltasar Breki Samper', 'Rob Bottin']`

### 12. `5a84eecd5542994c784dda8e` — **generation_or_hallucination** (Truy hồi đủ bằng chứng (evidence_all = 1) nhưng LLM trả lời sai / ảo giác)
- **Câu hỏi**: What type of group does Pablo Carballo and Argentine Air Force have in common?
- **Đáp án chuẩn**: `['military']` | **Dự đoán**: `Armed Forces of the Argentine Republic` (F1=0.00)
- **Gold docs**: `['Pablo Carballo', 'Argentine Air Force']` | **Context docs**: `['Pablo Carballo', 'Argentine Air Force', 'South America air forces maneuvers', 'Teodoro Waldner', 'Argentine Air Force Mobile Field Hospital', 'Servicio de Inteligencia de la Fuerza Aérea', 'Hector Fautario', 'Juan Gualberto Gómez Airport', 'Cicaré CK.1', 'Pagano Nunatak']`

### 13. `5ab741005542992aa3b8c800` — **generation_or_hallucination** (Truy hồi đủ bằng chứng (evidence_all = 1) nhưng LLM trả lời sai / ảo giác)
- **Câu hỏi**: Dan Hurley is the brother of which head coach of Arizona State's men's basketball team?
- **Đáp án chuẩn**: `['Robert Matthew Hurley']` | **Dự đoán**: `Bobby Hurley` (F1=0.40)
- **Gold docs**: `['Dan Hurley', 'Bobby Hurley']` | **Context docs**: `['Bobby Hurley', 'Dan Hurley', 'Bob Hurley', 'Nate Oats', 'Tim Esmay', 'Rudy Lavik', "Rhode Island Rams men's basketball", "2011–12 Wagner Seahawks men's basketball team", "2012–13 Wagner Seahawks men's basketball team", "2011 Dubai Tennis Championships – Men's Doubles"]`

### 14. `5a7633ad5542992db9473741` — **generation_or_hallucination** (Truy hồi đủ bằng chứng (evidence_all = 1) nhưng LLM trả lời sai / ảo giác)
- **Câu hỏi**: Which was fought earlier in our nation's history, the Seven Days Battles or the Battle of Manila?
- **Đáp án chuẩn**: `['The Seven Days Battles']` | **Dự đoán**: `Battle of Manila (1574)` (F1=0.00)
- **Gold docs**: `['Seven Days Battles', 'Battle of Manila (1945)']` | **Context docs**: `['Battle of Manila (1945)', 'Battle of Manila (1898)', 'Seven Days Battles', 'Battle of Manila (1574)', 'Seven Days Confederate order of battle', 'Battle of Bataan', 'Seven Days Union order of battle', 'Battle of Malvern Hill', "Battle of Gaines's Mill", 'Northern Virginia Campaign', 'Battle of Cross Keys', 'Battle of Port Republic']`

### 15. `5ae2994d554299492dc91c31` — **generation_or_hallucination** (Truy hồi đủ bằng chứng (evidence_all = 1) nhưng LLM trả lời sai / ảo giác)
- **Câu hỏi**: Which of the bands, Hot Snakes or UB40, has more band members?
- **Đáp án chuẩn**: `['UB40']` | **Dự đoán**: `unknown` (F1=0.00)
- **Gold docs**: `['Hot Snakes', 'UB40']` | **Context docs**: `['UB40', 'Hot Snakes', 'Audit in Progress', 'Peel Sessions (Hot Snakes EP)', 'John Reis', 'The Husbands', 'See You in Magic', 'Obits', 'The Walt', 'Hot Package', 'Rick Froberg']`

### 16. `5a7ce444554299683c1c63c1` — **constraint_or_hop_omission** (Bỏ sót điều kiện / thiếu bước suy luận (0 < evidence_recall < 1))
- **Câu hỏi**: Who played the crime boss considered the father of modern organized crime in the 1997 drama Hoodlum?
- **Đáp án chuẩn**: `['Andy García']` | **Dự đoán**: `unknown` (F1=0.00)
- **Gold docs**: `['Hoodlum (film)', 'Lucky Luciano']` | **Context docs**: `['Hoodlum (film)', 'Hoodlum (soundtrack)', 'Ang Utol Kong Hoodlum', 'Francis Tresham (game designer)', 'Kaydean', 'Bad Acid Trip', 'Live at Winterland 1978 (Avengers album)', 'Interscope Records', 'When Your Heart Stops Beating']`

### 17. `5ac283f7554299677310254a` — **constraint_or_hop_omission** (Bỏ sót điều kiện / thiếu bước suy luận (0 < evidence_recall < 1))
- **Câu hỏi**: Is Baiyin or Xinghua, Jiangsu a county-level city?
- **Đáp án chuẩn**: `['Xinghua () is a county-level city']` | **Dự đoán**: `Xinghua, Jiangsu` (F1=0.33)
- **Gold docs**: `['Baiyin', 'Xinghua, Jiangsu']` | **Context docs**: `['Baiyin', 'Baiyin District', 'Jiangyin dialect', 'Dainan', 'Xinghua High School', 'Xingcheng', 'Water Forest (Xinghua)', 'Liujiang District', 'Dafeng District', 'Du Zheheng', 'Hechen', 'Chushui Experimental School', 'Niu Jingyi']`

### 18. `5ac1a4ed5542994d76dcce90` — **constraint_or_hop_omission** (Bỏ sót điều kiện / thiếu bước suy luận (0 < evidence_recall < 1))
- **Câu hỏi**: Are William James and Bret Easton Ellis both screenwriters?
- **Đáp án chuẩn**: `['no']` | **Dự đoán**: `unknown` (F1=0.00)
- **Gold docs**: `['William James', 'Bret Easton Ellis']` | **Context docs**: `['Bret Easton Ellis', 'Imperial Bedrooms', 'The Informers', 'The Informers (2008 film)', 'Elmer Clifton', 'Patrick Bateman', 'Lunar Park', 'Dead Poets Society', 'George Mills (novel)', 'Camden College (fictional college)', 'Junk Mail (book)', 'James Garner filmography', 'The New Maverick', 'Cash McCall', 'Tom Rothrock', 'Shady Deal at Sunny Acres', 'The Notebook', 'Melbourne Underground Film Festival']`

### 19. `5a886b7555429938390d3f4d` — **generation_or_hallucination** (Truy hồi đủ bằng chứng (evidence_all = 1) nhưng LLM trả lời sai / ảo giác)
- **Câu hỏi**: When did the party inspired by Cacareco begin in Canada?
- **Đáp án chuẩn**: `['1960s']` | **Dự đoán**: `1963` (F1=0.00)
- **Gold docs**: `['Cacareco', 'Rhinoceros Party of Canada (1963–93)']` | **Context docs**: `['Cacareco', 'Siegmar Ohlemann', 'Rhinoceros Party of Canada (1963–93)', 'Crystal Mountain (British Columbia)', 'Revolutionary Communist Party of Canada', 'Inkwell (band)', 'National Advancement Party of Canada', 'Nora Rocha', 'Canada under British rule', 'List of accolades received by WALL-E', 'Politics of Canada', 'Snowkiting', 'Red deer', 'Frenemies (film)', 'Moose', 'The Husbands', 'Shahid U. H. Qureshi', "St. Joseph's Intermediate and Commercial School", 'The Famines (band)', 'Constitution of Alberta']`

### 20. `5ab5f75e554299637185c64b` — **generation_or_hallucination** (Truy hồi đủ bằng chứng (evidence_all = 1) nhưng LLM trả lời sai / ảo giác)
- **Câu hỏi**: What is both Grimaldi's Pizzeria and Papa Gino's primary menu item?
- **Đáp án chuẩn**: `['pizzas']` | **Dự đoán**: `pizza` (F1=0.00)
- **Gold docs**: `["Grimaldi's Pizzeria", "Papa Gino's"]` | **Context docs**: `["Grimaldi's Pizzeria", "Papa Gino's", "Gino's Pizza and Spaghetti", "Gino's East", "Gino's Hamburgers", "LaRosa's Pizzeria", "Papa Murphy's", "Tudor's Biscuit World", 'Greater Boston']`

## Phương pháp: `lightrag_naive` (82/300 câu F1 < 0.5)

### 1. `5a8141cc55429938b6142316` — **generation_or_hallucination** (Truy hồi đủ bằng chứng (evidence_all = 1) nhưng LLM trả lời sai / ảo giác)
- **Câu hỏi**: Are both Cynthia Mort and George Archainbaud American?
- **Đáp án chuẩn**: `['yes']` | **Dự đoán**: `No` (F1=0.00)
- **Gold docs**: `['Cynthia Mort', 'George Archainbaud']` | **Context docs**: `['George Archainbaud', 'Cynthia Mort', 'Alias French Gertie', 'Armand Castelmary', 'Marisha Chamberlin', 'George Seaton', 'Flying with Music', 'Dean Martin', 'Louisa Adams', 'Marie-Josée Lord']`

### 2. `5a80e468554299260e20a1a9` — **generation_or_hallucination** (Truy hồi đủ bằng chứng (evidence_all = 1) nhưng LLM trả lời sai / ảo giác)
- **Câu hỏi**: Was Suzanne Chun Oakland a member of the upper of lower chamber of the Hawaii State Legislature?
- **Đáp án chuẩn**: `['lower chamber']` | **Dự đoán**: `Both` (F1=0.00)
- **Gold docs**: `['Suzanne Chun Oakland', 'Hawaii Senate']` | **Context docs**: `['Suzanne Chun Oakland', 'Hawaii Senate', 'Hawaii State Legislature', 'Hawaii State Capitol', 'Alaska Legislature', 'Heavenly Creatures', 'Zachary Throne', 'Oregon Territorial Legislature', 'Doreen Ketchens', 'Reef Hawaiian Pro']`

### 3. `5a79bed05542994bb9457053` — **generation_or_hallucination** (Truy hồi đủ bằng chứng (evidence_all = 1) nhưng LLM trả lời sai / ảo giác)
- **Câu hỏi**: Who is younger, Dan Bejar and Makoto Koshinaka?
- **Đáp án chuẩn**: `['Makoto, born July 15, 1980']` | **Dự đoán**: `Makoto Koshinaka` (F1=0.29)
- **Gold docs**: `['Dan Bejar', 'Makoto Koshinaka']` | **Context docs**: `['Dan Bejar', 'Makoto Koshinaka', 'Mugihito', 'Destroyer (band)', 'Mahesh Manjrekar', 'Danja (record producer)', 'Dann Hume', 'Danny Boyle', 'Whiteout Conditions']`

### 4. `5adc53f75542996e6852530a` — **generation_or_hallucination** (Truy hồi đủ bằng chứng (evidence_all = 1) nhưng LLM trả lời sai / ảo giác)
- **Câu hỏi**: Are both Cypress and Ajuga genera?
- **Đáp án chuẩn**: `['no']` | **Dự đoán**: `Yes` (F1=0.00)
- **Gold docs**: `['Cypress', 'Ajuga']` | **Context docs**: `['Ajuga', 'Cypress', 'Libocedrus', 'Ajugeae', 'Abrus', 'Cupressus', 'Hydrangea', 'Cimicifuga', 'Chrysanthemum japonense', 'Cypress-pine']`

### 5. `5ac3090d5542990b17b154fc` — **wrong_distractor** (Truy hồi nhầm tài liệu nhiễu (không có tài liệu vàng))
- **Câu hỏi**: Operalia, The World Opera Competition helped launch the career of an operatic soprano of what nationality?
- **Đáp án chuẩn**: `['Bulgarian']` | **Dự đoán**: `American` (F1=0.00)
- **Gold docs**: `['Operalia, The World Opera Competition', 'Sonya Yoncheva']` | **Context docs**: `['Andrea Carroll (soprano)', 'Liao Changyong', 'Guanqun Yu', 'Maria Katzarava', 'Janet Williams (soprano)', 'Rachel Willis-Sørensen', 'Rita Fornia', 'Barbara Frittoli', 'Jane Henschel']`

### 6. `5a7616755542992d0ec06028` — **wrong_distractor** (Truy hồi nhầm tài liệu nhiễu (không có tài liệu vàng))
- **Câu hỏi**: Where is the county seat for people living in Henderson Point, Mississippi?
- **Đáp án chuẩn**: `['Gulfport, Biloxi']` | **Dự đoán**: `unknown` (F1=0.00)
- **Gold docs**: `['Henderson Point, Mississippi', 'Biloxi, Mississippi']` | **Context docs**: `['Courthouse Place', 'McIntosh County Seat War']`

### 7. `5a84eecd5542994c784dda8e` — **generation_or_hallucination** (Truy hồi đủ bằng chứng (evidence_all = 1) nhưng LLM trả lời sai / ảo giác)
- **Câu hỏi**: What type of group does Pablo Carballo and Argentine Air Force have in common?
- **Đáp án chuẩn**: `['military']` | **Dự đoán**: `Argentine Air Force` (F1=0.00)
- **Gold docs**: `['Pablo Carballo', 'Argentine Air Force']` | **Context docs**: `['Pablo Carballo', 'Argentine Air Force', 'South America air forces maneuvers', 'Teodoro Waldner', 'Cuerpo de Fuerzas Especiales', 'Argentine Air Force Mobile Field Hospital', 'Special Forces Regiment (Airborne)', 'Servicio de Inteligencia de la Fuerza Aérea', 'Hector Fautario', 'Carlos Santana']`

### 8. `5ab925c755429919ba4e23d6` — **generation_or_hallucination** (Truy hồi đủ bằng chứng (evidence_all = 1) nhưng LLM trả lời sai / ảo giác)
- **Câu hỏi**: J. Searle Dawley and Ken Annakin were both directors of what?
- **Đáp án chuẩn**: `['Kenneth Cooper "Ken" Annakin, OBE (10 August 1914 – 22 April 2009) was a prolific English film director.']` | **Dự đoán**: `films` (F1=0.00)
- **Gold docs**: `['J. Searle Dawley', 'Ken Annakin']` | **Context docs**: `['Ken Annakin', 'J. Searle Dawley', 'On the Broad Stairway', 'The Diamond Crown', 'Ken Kwapis', 'Trio (film)', 'Alan J. Pakula', 'Dan Ouellette', 'Robert Mulligan', "Bab's Diary"]`

### 9. `5a8d838955429941ae14dfe5` — **generation_or_hallucination** (Truy hồi đủ bằng chứng (evidence_all = 1) nhưng LLM trả lời sai / ảo giác)
- **Câu hỏi**: Eleventh Dream Day and The Shins are both rock bands from where?
- **Đáp án chuẩn**: `['United States']` | **Dự đoán**: `unknown` (F1=0.00)
- **Gold docs**: `['The Shins', 'Eleventh Dream Day']` | **Context docs**: `['The Shins', 'Eleventh Dream Day', 'Beet (album)', 'Doug McCombs', 'Sunny Day Real Estate', 'Prairie School Freakout', 'Melvins', 'John Reis', 'The Fire Theft', 'Lilys']`

### 10. `5addffff5542992200553bdd` — **constraint_or_hop_omission** (Bỏ sót điều kiện / thiếu bước suy luận (0 < evidence_recall < 1))
- **Câu hỏi**: How many Academy Awards did the film, in which Jimmy Bryant provided the singing voice for the character Tony, win ?
- **Đáp án chuẩn**: `['10']` | **Dự đoán**: `unknown` (F1=0.00)
- **Gold docs**: `['Jimmy Bryant (singer)', 'West Side Story (film)']` | **Context docs**: `['Jimmy Bryant (singer)', 'Triple Crown of Acting', 'Holly Hunter', 'Zachary Throne', 'Geoffrey Rush', 'Unbreakable (film)', 'Funny Face', 'Danny Boyle', 'Cheech Marin', 'Brian Ralston']`

### 11. `5ae694a15542991bbc976141` — **constraint_or_hop_omission** (Bỏ sót điều kiện / thiếu bước suy luận (0 < evidence_recall < 1))
- **Câu hỏi**: Why is Minister Pool important to Black Country and the West Midlands in England?
- **Đáp án chuẩn**: `['defence of the Cathedral']` | **Dự đoán**: `unknown` (F1=0.00)
- **Gold docs**: `['Minster Pool', 'Lichfield Cathedral']` | **Context docs**: `['Walsall', 'Black Country Living Museum', 'Tipton', 'Amal Clooney', 'Brierley Hill', 'Baron Plunket', 'Earl Cowper', "Ryan's Gig Guide", 'Peter Jackson', 'Minster Pool']`

### 12. `5a8408a9554299123d8c21d3` — **generation_or_hallucination** (Truy hồi đủ bằng chứng (evidence_all = 1) nhưng LLM trả lời sai / ảo giác)
- **Câu hỏi**: Which Canadian artist is credited with first coming up with the title of Various Positions?
- **Đáp án chuẩn**: `['Leonard Cohen']` | **Dự đoán**: `unknown` (F1=0.00)
- **Gold docs**: `['Various Positions (film)', 'Leonard Cohen']` | **Context docs**: `['Various Positions (film)', 'Various Positions Tour', 'Michel Lemieux', 'Mabel May', 'Lisa Lopes', 'Leonard Cohen', 'Makoto Koshinaka', 'William Arthur Irwin', "Daddy's Hands (band)", 'Kurt Voss']`

### 13. `5a8466a75542993344746108` — **generation_or_hallucination** (Truy hồi đủ bằng chứng (evidence_all = 1) nhưng LLM trả lời sai / ảo giác)
- **Câu hỏi**: What is the name of the so-called reform opera for Vienna that came before the one first performed in Vienna in the presence of Empress Maria Theresa?
- **Đáp án chuẩn**: `['"Alceste"']` | **Dự đoán**: `unknown` (F1=0.00)
- **Gold docs**: `['Paride ed Elena', 'Orfeo ed Euridice']` | **Context docs**: `['Orfeo ed Euridice', 'Paride ed Elena', 'Operetta (film)', 'Romolo ed Ersilia (Hasse)', 'Viennese Girls', 'Maria Theresa (film)', 'Gottlieb Muffat', 'Maria Theresa (disambiguation)', 'Maria Theresa thaler', 'Gently My Songs Entreat']`

### 14. `5a74f8bd5542993748c8976a` — **constraint_or_hop_omission** (Bỏ sót điều kiện / thiếu bước suy luận (0 < evidence_recall < 1))
- **Câu hỏi**: Which head coach has led their team for a longer period of time, Tim Cluess or Steve Prohm?
- **Đáp án chuẩn**: `['Tim Cluess']` | **Dự đoán**: `unknown` (F1=0.00)
- **Gold docs**: `["2015–16 Iona Gaels men's basketball team", "2015–16 Iowa State Cyclones men's basketball team"]` | **Context docs**: `['David Hobbs (basketball)', "2015–16 Iowa State Cyclones men's basketball team", 'Abso Lutely Productions', 'Heisman curse', 'Tim Esmay', 'Check It Out! with Dr. Steve Brule', 'Mike Long (American businessman)', 'Trinidad and Tobago League Cup', 'Mike Babcock', 'List of New Orleans Pelicans head coaches']`

### 15. `5ac3bab155429939154138fb` — **generation_or_hallucination** (Truy hồi đủ bằng chứng (evidence_all = 1) nhưng LLM trả lời sai / ảo giác)
- **Câu hỏi**: The House of Hanover held the British throne until after Victoria's death, when it was past to the dynasty that ruled which duchy?
- **Đáp án chuẩn**: `['Ernestine']` | **Dự đoán**: `Saxe-Coburg and Gotha` (F1=0.00)
- **Gold docs**: `['House of Hanover', 'House of Saxe-Coburg and Gotha']` | **Context docs**: `['House of Hanover', 'House of Oldenburg', 'Prince Christian of Hanover (born 1985)', 'Principality of Calenberg', 'Succession to the British throne', 'Duchy of Bernstadt', 'House of Saxe-Coburg and Gotha', 'List of consorts of Tuscany', 'Harald II of Denmark']`

### 16. `5a7dedef5542995f4f40231a` — **generation_or_hallucination** (Truy hồi đủ bằng chứng (evidence_all = 1) nhưng LLM trả lời sai / ảo giác)
- **Câu hỏi**: Which English actor, comedian and singer is featured in Chalk and Cheese?
- **Đáp án chuẩn**: `['Michael Patrick Smith']` | **Dự đoán**: `Michael Crawford` (F1=0.40)
- **Gold docs**: `['Chalk and Cheese', 'Michael Crawford']` | **Context docs**: `['Chalk and Cheese', 'Ken Barrie', 'Michael Crawford', 'Richard Cheese', 'Robin Chalk', 'Billy Idol', 'Cheech Marin', 'Alan Young', 'Tommy Knight', 'Dean Martin']`

### 17. `5ae7edee554299540e5a56ad` — **generation_or_hallucination** (Truy hồi đủ bằng chứng (evidence_all = 1) nhưng LLM trả lời sai / ảo giác)
- **Câu hỏi**: The Church of the Guanche People was founded in the city that is on the most populated island of what larger area?
- **Đáp án chuẩn**: `['Macaronesia']` | **Dự đoán**: `Canary Islands` (F1=0.00)
- **Gold docs**: `['Church of the Guanche People', 'Tenerife']` | **Context docs**: `['Church of the Guanche People', 'Tenerife', 'Mactan', 'Wheeling Island', 'Guanche mummies', 'Câmara de Lobos', 'Pungdo', 'Greater Boston', 'Tema', 'Chefette']`

### 18. `5a7633ad5542992db9473741` — **generation_or_hallucination** (Truy hồi đủ bằng chứng (evidence_all = 1) nhưng LLM trả lời sai / ảo giác)
- **Câu hỏi**: Which was fought earlier in our nation's history, the Seven Days Battles or the Battle of Manila?
- **Đáp án chuẩn**: `['The Seven Days Battles']` | **Dự đoán**: `Battle of Manila (1574)` (F1=0.00)
- **Gold docs**: `['Seven Days Battles', 'Battle of Manila (1945)']` | **Context docs**: `['Battle of Manila (1945)', 'Battle of Manila (1898)', 'Seven Days Battles', 'Battle of Manila (1574)', 'Seven Days Confederate order of battle', 'Battle of Bataan', 'Seven Days Union order of battle', 'Battle of Malvern Hill', 'Battle of Saipan', "Battle of Gaines's Mill"]`

### 19. `5abc25b6554299700f9d77f9` — **generation_or_hallucination** (Truy hồi đủ bằng chứng (evidence_all = 1) nhưng LLM trả lời sai / ảo giác)
- **Câu hỏi**: Which band has released more albums with their original members, Sick Puppies or Third Eye Blind?
- **Đáp án chuẩn**: `['Sick Puppies']` | **Dự đoán**: `unknown` (F1=0.00)
- **Gold docs**: `['Sick Puppies', 'Third Eye Blind']` | **Context docs**: `['Third Eye Blind', 'Third Eye Blind (album)', 'Blue (Third Eye Blind album)', 'Sick Puppies', 'Stephan Jenkins', 'Out of the Vein', 'Kevin Cadogan', 'Red Star (EP)', 'Sick Puppies EP', 'Lisa Lopes']`

### 20. `5adbe1b355429944faac23a0` — **generation_or_hallucination** (Truy hồi đủ bằng chứng (evidence_all = 1) nhưng LLM trả lời sai / ảo giác)
- **Câu hỏi**: Who wrote shorter stories, Raymond Carver or Lydia Davis?
- **Đáp án chuẩn**: `['Lydia Davis']` | **Dự đoán**: `unknown` (F1=0.00)
- **Gold docs**: `['Lydia Davis', 'Raymond Carver']` | **Context docs**: `['Lydia Davis', 'Raymond Carver', 'Little Things (short story)', 'Raymond Carver bibliography', 'Carol Sklenicka', "Where I'm Calling From", 'Doris Lessing', 'Elephant (stories)', 'Short Cuts (film)', 'Jenny Diski']`

## Phương pháp: `raptor` (85/300 câu F1 < 0.5)

### 1. `5a77c74155429967ab105291` — **generation_or_hallucination** (Truy hồi đủ bằng chứng (evidence_all = 1) nhưng LLM trả lời sai / ảo giác)
- **Câu hỏi**: Which band formed in England, Of Montreal or Vib Gyor?
- **Đáp án chuẩn**: `['Vib Gyor was a band that was formed in Leeds, England.']` | **Dự đoán**: `Vib Gyor` (F1=0.33)
- **Gold docs**: `['Of Montreal', 'Vib Gyor']` | **Context docs**: `['Vib Gyor', 'Of Montreal', 'Destroyer (band)', 'The Secret (Vib Gyor EP)', 'Inkwell (band)', 'Sons of the Desert (band)', 'Underoath', 'Awolnation', 'Holopaw', 'Creed (band)', 'Radford (band)', 'Cardiant', 'The Nod', 'A Cry Farewell', 'Superdrag']`

### 2. `5ab9d6ef5542994dbf01985b` — **generation_or_hallucination** (Truy hồi đủ bằng chứng (evidence_all = 1) nhưng LLM trả lời sai / ảo giác)
- **Câu hỏi**: What country of origin does  Dana Ivey and Two Weeks Notice have in common?
- **Đáp án chuẩn**: `['American']` | **Dự đoán**: `United States` (F1=0.00)
- **Gold docs**: `['Dana Ivey', 'Two Weeks Notice']` | **Context docs**: `['Dana Ivey', 'Heather Burns', "Amy O'Neill", 'Rachelle Henry', 'Holly Hunter', 'Tara Conner', 'Theresa Randle', 'Two Weeks Notice', 'RaVaughn', 'Nate Butler', 'Cherushii', 'Annie Lennox', 'Tionne Watkins', 'Lisa Lopes', 'Adrienne Bailon', 'The Cheetah Girls (group)', 'TLC (group)', 'Anna Graceman', 'Jaclyn Stapp', 'St. Beauty', 'Zach Crowell', 'R U the Girl', 'Odell Borg', 'Wengie']`

### 3. `5a7616755542992d0ec06028` — **constraint_or_hop_omission** (Bỏ sót điều kiện / thiếu bước suy luận (0 < evidence_recall < 1))
- **Câu hỏi**: Where is the county seat for people living in Henderson Point, Mississippi?
- **Đáp án chuẩn**: `['Gulfport, Biloxi']` | **Dự đoán**: `unknown` (F1=0.00)
- **Gold docs**: `['Henderson Point, Mississippi', 'Biloxi, Mississippi']` | **Context docs**: `['Henderson Point, Mississippi', 'Henderson County, Kentucky', 'Henderson, Texas', 'Hendersonville, North Carolina', 'Kentucky County, Virginia', 'Garrard County, Kentucky', 'McIntosh County Seat War', 'Oldham County, Kentucky', 'Casey County, Kentucky', 'Raeford, North Carolina']`

### 4. `5a84eecd5542994c784dda8e` — **generation_or_hallucination** (Truy hồi đủ bằng chứng (evidence_all = 1) nhưng LLM trả lời sai / ảo giác)
- **Câu hỏi**: What type of group does Pablo Carballo and Argentine Air Force have in common?
- **Đáp án chuẩn**: `['military']` | **Dự đoán**: `Argentine Air Force` (F1=0.00)
- **Gold docs**: `['Pablo Carballo', 'Argentine Air Force']` | **Context docs**: `['Pablo Carballo', 'Argentine Air Force', 'Teodoro Waldner', 'Argentine Air Force Mobile Field Hospital', 'Servicio de Inteligencia de la Fuerza Aérea', 'Hector Fautario', 'South America air forces maneuvers']`

### 5. `5ab925c755429919ba4e23d6` — **generation_or_hallucination** (Truy hồi đủ bằng chứng (evidence_all = 1) nhưng LLM trả lời sai / ảo giác)
- **Câu hỏi**: J. Searle Dawley and Ken Annakin were both directors of what?
- **Đáp án chuẩn**: `['Kenneth Cooper "Ken" Annakin, OBE (10 August 1914 – 22 April 2009) was a prolific English film director.']` | **Dự đoán**: `films` (F1=0.00)
- **Gold docs**: `['J. Searle Dawley', 'Ken Annakin']` | **Context docs**: `['Ken Annakin', 'J. Searle Dawley', 'On the Broad Stairway', 'The Diamond Crown', "Bab's Diary", "Bab's Burglar", 'The Pelican Brief (film)', "A Woman's Triumph", 'The Death Dance (film)', "Bab's Matinee Idol", 'Caprice (1913 film)']`

### 6. `5a8408a9554299123d8c21d3` — **constraint_or_hop_omission** (Bỏ sót điều kiện / thiếu bước suy luận (0 < evidence_recall < 1))
- **Câu hỏi**: Which Canadian artist is credited with first coming up with the title of Various Positions?
- **Đáp án chuẩn**: `['Leonard Cohen']` | **Dự đoán**: `unknown` (F1=0.00)
- **Gold docs**: `['Various Positions (film)', 'Leonard Cohen']` | **Context docs**: `['Various Positions (film)', 'Various Positions Tour', 'Michel Lemieux', 'Mabel May', 'Lisa Lopes']`

### 7. `5a8fa2955542992414482b11` — **generation_or_hallucination** (Truy hồi đủ bằng chứng (evidence_all = 1) nhưng LLM trả lời sai / ảo giác)
- **Câu hỏi**: Which film was directed by Wayne Coles-Janess, Tender Fictions or Bougainville – Our Island Our Fight?
- **Đáp án chuẩn**: `['Bougainville']` | **Dự đoán**: `Bougainville – Our Island Our Fight` (F1=0.29)
- **Gold docs**: `['Tender Fictions', 'Bougainville – Our Island Our Fight']` | **Context docs**: `['Bougainville – Our Island Our Fight', 'Tender Fictions', 'Remember the Titans', 'Deterrence (film)', 'The Contender (2000 film)', 'Dying of the Light (film)', 'Superman IV: The Quest for Peace', 'Larry Groupé', 'The Last Castle', 'Resurrecting the Champ', 'Last Man Standing (1996 film)', 'The Boys in Company C', "Je suis né d'une cigogne", 'Killing Reagan (film)', 'The Taking of Power by Louis XIV', 'The Death of Louis XIV', 'The Coconut Revolution', 'Wayne Coles-Janess']`

### 8. `5ae694a15542991bbc976141` — **generation_or_hallucination** (Truy hồi đủ bằng chứng (evidence_all = 1) nhưng LLM trả lời sai / ảo giác)
- **Câu hỏi**: Why is Minister Pool important to Black Country and the West Midlands in England?
- **Đáp án chuẩn**: `['defence of the Cathedral']` | **Dự đoán**: `unknown` (F1=0.00)
- **Gold docs**: `['Minster Pool', 'Lichfield Cathedral']` | **Context docs**: `['Walsall', 'Minster Pool', 'Lichfield Cathedral', 'Black Country Living Museum', 'Nick Powell', 'Trent Alexander-Arnold', 'South Liverpool F.C.', 'John Alexander (footballer, born 1955)', 'Tipton']`

### 9. `5ac308135542990b17b154f4` — **generation_or_hallucination** (Truy hồi đủ bằng chứng (evidence_all = 1) nhưng LLM trả lời sai / ảo giác)
- **Câu hỏi**: Christopher I of Denmark succeeded his brother, who was king during what period?
- **Đáp án chuẩn**: `['1241 until his death in 1250']` | **Dự đoán**: `1252` (F1=0.00)
- **Gold docs**: `['Christopher I of Denmark', 'Eric IV of Denmark']` | **Context docs**: `['Christopher I of Denmark', 'Eric IV of Denmark', 'Eric III of Denmark', 'Harald II of Denmark', 'Eric II of Denmark']`

### 10. `5ac283f7554299677310254a` — **generation_or_hallucination** (Truy hồi đủ bằng chứng (evidence_all = 1) nhưng LLM trả lời sai / ảo giác)
- **Câu hỏi**: Is Baiyin or Xinghua, Jiangsu a county-level city?
- **Đáp án chuẩn**: `['Xinghua () is a county-level city']` | **Dự đoán**: `Xinghua, Jiangsu` (F1=0.33)
- **Gold docs**: `['Baiyin', 'Xinghua, Jiangsu']` | **Context docs**: `['Baiyin', 'Xinghua, Jiangsu', 'Baiyin District', 'Jiangyin dialect', 'Changshu', 'Water Forest (Xinghua)', 'Yandang Mountains', 'Xia Yunyi', 'Changle District']`

### 11. `5ae7edee554299540e5a56ad` — **generation_or_hallucination** (Truy hồi đủ bằng chứng (evidence_all = 1) nhưng LLM trả lời sai / ảo giác)
- **Câu hỏi**: The Church of the Guanche People was founded in the city that is on the most populated island of what larger area?
- **Đáp án chuẩn**: `['Macaronesia']` | **Dự đoán**: `Spain` (F1=0.00)
- **Gold docs**: `['Church of the Guanche People', 'Tenerife']` | **Context docs**: `['Church of the Guanche People', 'Tenerife', 'Mactan', 'Wheeling Island', 'Guanche mummies']`

### 12. `5ac3bab155429939154138fb` — **generation_or_hallucination** (Truy hồi đủ bằng chứng (evidence_all = 1) nhưng LLM trả lời sai / ảo giác)
- **Câu hỏi**: The House of Hanover held the British throne until after Victoria's death, when it was past to the dynasty that ruled which duchy?
- **Đáp án chuẩn**: `['Ernestine']` | **Dự đoán**: `Saxe-Coburg and Gotha` (F1=0.00)
- **Gold docs**: `['House of Hanover', 'House of Saxe-Coburg and Gotha']` | **Context docs**: `['House of Hanover', 'House of Oldenburg', 'Prince Christian of Hanover (born 1985)', 'Principality of Calenberg', 'Succession to the British throne', 'Duchy of Bernstadt', 'House of Saxe-Coburg and Gotha', 'List of consorts of Tuscany', 'Line of succession to the former Romanian throne', 'Prince Hridayendra of Nepal', 'Ernest Augustus, King of Hanover', 'Harald II of Denmark', 'Christopher I of Denmark', 'Eric III of Denmark', 'Eric IV of Denmark', 'Eric II of Denmark', 'Philip V of Spain', 'King Kang of Chu', 'Odoacer', 'Feng Xingxi']`

### 13. `5adfdef9554299025d62a36b` — **generation_or_hallucination** (Truy hồi đủ bằng chứng (evidence_all = 1) nhưng LLM trả lời sai / ảo giác)
- **Câu hỏi**: Where was the first governor after the The Missouri Compromise from?
- **Đáp án chuẩn**: `['Bath, Maine']` | **Dự đoán**: `Massachusetts` (F1=0.00)
- **Gold docs**: `['Maine gubernatorial election, 1820', 'William King (governor)']` | **Context docs**: `['Missouri Compromise', 'Compromise of 1790', 'Maine gubernatorial election, 1820', 'Henry Smith Lane', 'William King (governor)', 'John Bowman (pioneer)', 'Benjamin Logan', 'John Logan (pioneer)']`

### 14. `5abbcfaf5542993f40c73ba9` — **constraint_or_hop_omission** (Bỏ sót điều kiện / thiếu bước suy luận (0 < evidence_recall < 1))
- **Câu hỏi**: Nicole Gordon won a silver medal with Sara Petersen int he women's doubles at a competition held in what city?
- **Đáp án chuẩn**: `['Manchester']` | **Dự đoán**: `unknown` (F1=0.00)
- **Gold docs**: `['Nicole Gordon (badminton)', '2002 Commonwealth Games']` | **Context docs**: `['Nicole Gordon (badminton)', 'Simon Aspelin', '2008 Swedish Open – Doubles', "2014 Rogers Cup – Women's Doubles", '2007 St. Petersburg Open – Doubles', '2008 Hypo Group Tennis International – Doubles', "2011 Dubai Tennis Championships – Men's Doubles", '2008 Wimbledon Championships – Mixed Doubles', 'Sharon Walraven', 'Rachel Willis-Sørensen', 'Skip Bolen', 'Norine Burgess', 'Jane Henschel', 'Andrea Carroll (soprano)', 'Doreen Ketchens', 'Fred Hersch', 'List of Nobel laureates in Physiology or Medicine', 'Barbara Frittoli', 'Anna Aglatova', 'Janet Williams (soprano)', 'Nate Butler', 'RaVaughn', 'Lawrence A. Gordon', 'Anna Nechaeva', 'Monica Lynn', 'Vladimir Ashkenazy', 'TLC (group)', 'R U the Girl', 'Paul Soniat', 'Annie Lennox', 'Peter C. Doherty', 'Bogdan Volkov', 'Maria Katzarava', 'Liao Changyong', 'St. Beauty', 'Jaclyn Stapp', 'Guanqun Yu', 'Tionne Watkins', 'David M. Sever', 'Marie-Josée Lord', 'Pedram Hamrah', 'Sonya Yoncheva', 'François Englert', 'Steven K. Galson', 'Rolf M. Zinkernagel', 'The Cheetah Girls (group)', 'Nadezhda Dukstulskaite', 'Richard W. Aldrich', 'Adrienne Bailon', 'Charlie Albright', 'Lisa Lopes', 'Michel Lemieux', 'Cherushii', 'Antje Boetius', 'David M. Arden', 'Robin Wilson (eco-designer)', 'Rochelle Buffenstein', 'Jane Rhodes', 'Andrea Robinson (singer)', 'Operalia, The World Opera Competition', 'Ekhard Salje', 'David Snowdon', 'Marisha Chamberlin', 'Rita Fornia', 'Ao Li', 'Joseph Calleja', 'Anna Graceman', 'George Lynn (composer)', 'Odell Borg', 'Ron Bechet', 'Daniel Mills (biologist)', 'Ric Weiland', 'Alan Kamil', 'Kenneth Hess', 'Jeremy Lewis', 'Zach Crowell', 'Andrew Lippa', 'William McGinnis']`

### 15. `5a8466a75542993344746108` — **generation_or_hallucination** (Truy hồi đủ bằng chứng (evidence_all = 1) nhưng LLM trả lời sai / ảo giác)
- **Câu hỏi**: What is the name of the so-called reform opera for Vienna that came before the one first performed in Vienna in the presence of Empress Maria Theresa?
- **Đáp án chuẩn**: `['"Alceste"']` | **Dự đoán**: `unknown` (F1=0.00)
- **Gold docs**: `['Paride ed Elena', 'Orfeo ed Euridice']` | **Context docs**: `['Orfeo ed Euridice', 'Paride ed Elena', 'Romolo ed Ersilia (Hasse)', 'The Carp (opera)', 'Arlecchino (opera)', 'The Padlock', 'Teatro Giuseppe Verdi', 'List of major opera composers', 'The Consul', 'Suor Angelica', 'Benjamin Britten', 'Ferdinando Provesi', 'The Spectre Knight', 'Pagliacci', 'Armand Castelmary', 'Il trittico', 'Bernhard Bötel', 'Giuseppe Verdi', 'Ambroise Thomas', 'Verdi, the King of Melody', 'Masques (Debussy)', 'Il cappello di paglia di Firenze', 'Uncle Samuel', "Commedia dell'arte", 'The Lesson', 'Exit the King', 'Niccolò Barbieri', 'Victims of Duty', 'A Christmas Carol', 'The Killer (play)', 'The New Tenant', "Tartaglia (commedia dell'arte)", "Edward Albee's At Home at the Zoo", 'Harlequin', 'Giovacchino Forzano', 'Three Tall Women', 'Pedrolino', 'Lonely Planet (play)', 'A Predicament', 'Il Piacere', 'Columbina', 'The Zoo Story', 'Pierrot lunaire (book)', 'Finding the Sun', "La Surprise de l'amour", 'Gilles (stock character)', 'Operetta (film)']`

### 16. `5a7dbc175542995ed0d1666b` — **generation_or_hallucination** (Truy hồi đủ bằng chứng (evidence_all = 1) nhưng LLM trả lời sai / ảo giác)
- **Câu hỏi**: What russian Marxist revolutionary born in 1875 was part of the Vpered organization?
- **Đáp án chuẩn**: `['Anatoly Vasilyevich Lunacharsky']` | **Dự đoán**: `unknown` (F1=0.00)
- **Gold docs**: `['Vpered', 'Anatoly Lunacharsky']` | **Context docs**: `['Vpered', 'Vladimir Bazarov', 'Matvey Skobelev', 'Apollinariya Yakubova', 'Anatoly Lunacharsky', 'Martemyan Ryutin', 'You Fell Victim to a Fateful Struggle', 'Aleksandra Sokolovskaya', 'Sergey Yustinovich Bagotsky', 'Bandi Sailu']`

### 17. `5abc25b6554299700f9d77f9` — **generation_or_hallucination** (Truy hồi đủ bằng chứng (evidence_all = 1) nhưng LLM trả lời sai / ảo giác)
- **Câu hỏi**: Which band has released more albums with their original members, Sick Puppies or Third Eye Blind?
- **Đáp án chuẩn**: `['Sick Puppies']` | **Dự đoán**: `unknown` (F1=0.00)
- **Gold docs**: `['Sick Puppies', 'Third Eye Blind']` | **Context docs**: `['Third Eye Blind', 'Third Eye Blind (album)', 'Blue (Third Eye Blind album)', 'Sick Puppies', 'Stephan Jenkins']`

### 18. `5ae54c085542992663a4f1c4` — **constraint_or_hop_omission** (Bỏ sót điều kiện / thiếu bước suy luận (0 < evidence_recall < 1))
- **Câu hỏi**: What are some other areas that share a common deer species with the forests of Mara and Mondrem?
- **Đáp án chuẩn**: `['New Zealand, Canada, the United States, the Falkland Islands, and Peru.']` | **Dự đoán**: `unknown` (F1=0.00)
- **Gold docs**: `['Forests of Mara and Mondrem', 'Fallow deer']` | **Context docs**: `['Forests of Mara and Mondrem', 'Marsh deer', 'Red deer', 'Moose', 'Visayan spotted deer', 'Indian muntjac', 'White-bellied musk deer', 'Sri Lankan sambar deer', 'Polar bear', 'Ursus maritimus tyrannus', 'Black tern', 'Arturo (polar bear)', 'Niolamia', 'Smiley (alligator)', 'Hikoboshi', 'Trans-Baikal conifer forests', 'Balrampur district', 'Ismoil Somoni Peak', 'Bokhtar District', 'Tajikistani somoni', 'Ismoili Somoni']`

### 19. `5abd05e655429965836004f1` — **constraint_or_hop_omission** (Bỏ sót điều kiện / thiếu bước suy luận (0 < evidence_recall < 1))
- **Câu hỏi**: What was the companion piece that Poe's brother published?
- **Đáp án chuẩn**: `['"The Whalestoe Letters"']` | **Dự đoán**: `unknown` (F1=0.00)
- **Gold docs**: `['Haunted (Poe album)', 'House of Leaves']` | **Context docs**: `['Haunted (Poe album)', 'A Predicament', 'The Picture of Dorian Gray', 'Dorian Gray (character)', 'A Portrait of Dorian Gray', 'The Picture of Dorian Gray (1910 film)', 'The Picture of Dorian Gray (1945 film)', 'Dorian Gray (disambiguation)', 'Dorian Gray (1970 film)', 'El retrato de Dorian Gray', 'The Picture of Dorian Gray (1917 film)', 'Edward Albee']`

### 20. `5adbe1b355429944faac23a0` — **generation_or_hallucination** (Truy hồi đủ bằng chứng (evidence_all = 1) nhưng LLM trả lời sai / ảo giác)
- **Câu hỏi**: Who wrote shorter stories, Raymond Carver or Lydia Davis?
- **Đáp án chuẩn**: `['Lydia Davis']` | **Dự đoán**: `unknown` (F1=0.00)
- **Gold docs**: `['Lydia Davis', 'Raymond Carver']` | **Context docs**: `['Lydia Davis', 'Raymond Carver', 'Little Things (short story)', 'Raymond Carver bibliography', 'Carol Sklenicka']`

## Phương pháp: `raptor_hybrid` (95/300 câu F1 < 0.5)

### 1. `5a72ac8a5542992359bc3164` — **generation_or_hallucination** (Truy hồi đủ bằng chứng (evidence_all = 1) nhưng LLM trả lời sai / ảo giác)
- **Câu hỏi**: Which body of water required more intensive man made barriers the Dundee Canal or Lake Worth Lagoon?
- **Đáp án chuẩn**: `['The Dundee Canal']` | **Dự đoán**: `unknown` (F1=0.00)
- **Gold docs**: `['Dundee Canal', 'Lake Worth Lagoon']` | **Context docs**: `['Lake Worth Lagoon', 'Lake Worth, Florida', 'Dundee Canal', 'South Lake Worth Inlet', 'Lake Worth Inlet', 'Lake Osborne', 'Lake Worth Community High School', 'Lake Worth Historical Museum', 'Lake Worth station']`

### 2. `5abb30755542996cc5e49fd8` — **constraint_or_hop_omission** (Bỏ sót điều kiện / thiếu bước suy luận (0 < evidence_recall < 1))
- **Câu hỏi**: Ronald Reagan and George H. W. Bush both held which position in office?
- **Đáp án chuẩn**: `['President of the United States']` | **Dự đoán**: `President` (F1=0.40)
- **Gold docs**: `['Presidency of Ronald Reagan', 'George H. W. Bush']` | **Context docs**: `['Presidency of Ronald Reagan', 'First inauguration of Ronald Reagan', 'Second inauguration of Ronald Reagan', 'Reagan Democrat', 'William Flynn Martin']`

### 3. `5a84cf175542992a431d1aa2` — **generation_or_hallucination** (Truy hồi đủ bằng chứng (evidence_all = 1) nhưng LLM trả lời sai / ảo giác)
- **Câu hỏi**: Which band has more constant members, Lilys or Ratatat?
- **Đáp án chuẩn**: `['Ratatat']` | **Dự đoán**: `Lilys` (F1=0.00)
- **Gold docs**: `['Lilys', 'Ratatat']` | **Context docs**: `['Lilys', 'Ratatat', 'Precollection', 'Obits', 'Rick Froberg', 'See You in Magic', 'Hot Snakes', 'Dick Delicious and The Tasty Testicles', 'The Primitives']`

### 4. `5adbe1b355429944faac23a0` — **generation_or_hallucination** (Truy hồi đủ bằng chứng (evidence_all = 1) nhưng LLM trả lời sai / ảo giác)
- **Câu hỏi**: Who wrote shorter stories, Raymond Carver or Lydia Davis?
- **Đáp án chuẩn**: `['Lydia Davis']` | **Dự đoán**: `unknown` (F1=0.00)
- **Gold docs**: `['Lydia Davis', 'Raymond Carver']` | **Context docs**: `['Lydia Davis', 'Raymond Carver bibliography', 'Raymond Carver', 'Little Things (short story)', "Where I'm Calling From"]`

### 5. `5a7a4f335542990198eaf11e` — **generation_or_hallucination** (Truy hồi đủ bằng chứng (evidence_all = 1) nhưng LLM trả lời sai / ảo giác)
- **Câu hỏi**: Who is from farther west, Kings of Convenience or Belle and Sebastian?
- **Đáp án chuẩn**: `['Belle and Sebastian']` | **Dự đoán**: `Kings of Convenience` (F1=0.00)
- **Gold docs**: `['Kings of Convenience', 'Belle and Sebastian']` | **Context docs**: `['Kings of Convenience', 'Belle and Sebastian', 'APB (band)', 'Turning Point (UK band)', 'The Agents (English band)', 'G.a.s. Drummers', 'Bloc Party', 'Fliper', 'Electric Guitars', 'Sleeper (band)', 'UB40', 'Greg Davis (musician)', 'Erdem Helvacıoğlu', 'Demons (band)', 'The Primitives', 'Melvins', 'The Husbands', 'The Walt', 'The Famines (band)', 'The Preytells', 'Wolf Alice', 'Bullmoose', 'Lilys', "Daddy's Hands (band)", 'The Leftovers (Australian band)', 'The Thumbs', 'The Shins', 'The Flowers of Romance (band)', 'Awolnation', 'Of Montreal', 'Forest for the Trees', 'Teddy and the Pandas', "Jefferson's Tree of Liberty", 'Sons of the Desert (band)', 'Brand X', 'Onyx (Cornish band)', 'The Badgeman', 'Cardiant', 'Inkwell (band)', 'Holopaw', 'Creed (band)', 'SWMRS', 'Radford (band)', 'Nitty Gritty Dirt Band', 'Louis XIV (band)', 'Garrett Hammond', 'Ex Pistols', 'The Nod', 'Catfish Haven', 'The Dead Milkmen', 'A Cry Farewell', 'The J. Geils Band', 'Underoath', 'Digital Summer', 'Superdrag', 'Kill Hannah']`

### 6. `5a80e468554299260e20a1a9` — **generation_or_hallucination** (Truy hồi đủ bằng chứng (evidence_all = 1) nhưng LLM trả lời sai / ảo giác)
- **Câu hỏi**: Was Suzanne Chun Oakland a member of the upper of lower chamber of the Hawaii State Legislature?
- **Đáp án chuẩn**: `['lower chamber']` | **Dự đoán**: `Both` (F1=0.00)
- **Gold docs**: `['Suzanne Chun Oakland', 'Hawaii Senate']` | **Context docs**: `['Suzanne Chun Oakland', 'Hawaii Senate', 'Hawaii State Legislature', 'Hawaii State Capitol', 'Alaska Legislature', 'Oregon Territorial Legislature', 'Maryland General Assembly']`

### 7. `5a8408a9554299123d8c21d3` — **constraint_or_hop_omission** (Bỏ sót điều kiện / thiếu bước suy luận (0 < evidence_recall < 1))
- **Câu hỏi**: Which Canadian artist is credited with first coming up with the title of Various Positions?
- **Đáp án chuẩn**: `['Leonard Cohen']` | **Dự đoán**: `unknown` (F1=0.00)
- **Gold docs**: `['Various Positions (film)', 'Leonard Cohen']` | **Context docs**: `['Various Positions (film)', 'Various Positions Tour', 'Michel Lemieux', 'William Arthur Irwin', 'Mabel May']`

### 8. `5a8141cc55429938b6142316` — **generation_or_hallucination** (Truy hồi đủ bằng chứng (evidence_all = 1) nhưng LLM trả lời sai / ảo giác)
- **Câu hỏi**: Are both Cynthia Mort and George Archainbaud American?
- **Đáp án chuẩn**: `['yes']` | **Dự đoán**: `No` (F1=0.00)
- **Gold docs**: `['Cynthia Mort', 'George Archainbaud']` | **Context docs**: `['George Archainbaud', 'Cynthia Mort', 'Alias French Gertie', 'Campus Confessions', 'Midnight Alibi', 'Chicken Every Sunday', 'Short Cuts (film)', 'Chicken Ranch (film)', 'Curtain Up', 'Unglassed Windows Cast a Terrible Reflection', 'Interim (film)', "Cat's Cradle (film)"]`

### 9. `5a83a7e15542992ef85e2347` — **generation_or_hallucination** (Truy hồi đủ bằng chứng (evidence_all = 1) nhưng LLM trả lời sai / ảo giác)
- **Câu hỏi**: Who voices Homer Simpson's character on the animated television series? 
- **Đáp án chuẩn**: `['Daniel Louis Castellaneta']` | **Dự đoán**: `Dan Castellaneta` (F1=0.40)
- **Gold docs**: `['Homer Simpson', 'Dan Castellaneta']` | **Context docs**: `['Homer Simpson', 'Dan Castellaneta', 'Grampa Simpson', 'Mona Simpson (The Simpsons)', 'Ned Flanders', 'Citizen Joe', "Santa's Little Helper", 'Moe Szyslak']`

### 10. `5ac283f7554299677310254a` — **generation_or_hallucination** (Truy hồi đủ bằng chứng (evidence_all = 1) nhưng LLM trả lời sai / ảo giác)
- **Câu hỏi**: Is Baiyin or Xinghua, Jiangsu a county-level city?
- **Đáp án chuẩn**: `['Xinghua () is a county-level city']` | **Dự đoán**: `Xinghua, Jiangsu` (F1=0.33)
- **Gold docs**: `['Baiyin', 'Xinghua, Jiangsu']` | **Context docs**: `['Xinghua, Jiangsu', 'Baiyin', 'Jiangyin dialect', 'Changshu', 'Water Forest (Xinghua)', 'Yandang Mountains', 'Xia Yunyi', 'Changle District', 'Xingcheng', 'Hechen', 'Longkou', 'Pungdo', "The Nan'ao General Headquarters", 'Hanzhong University', 'Baiyin District']`

### 11. `5a72abb95542992359bc3162` — **constraint_or_hop_omission** (Bỏ sót điều kiện / thiếu bước suy luận (0 < evidence_recall < 1))
- **Câu hỏi**: Which film was not a 3D computer-animation Cars 3 or Smith!?
- **Đáp án chuẩn**: `['Smith!']` | **Dự đoán**: `Cars 3 (2009 film)` (F1=0.00)
- **Gold docs**: `['Smith!', 'Cars 3']` | **Context docs**: `['Cars 3', 'Cars 3 (2009 film)', 'Cars 3: Driven to Win', 'Lightning McQueen', 'Get a Horse!']`

### 12. `5ac1a4ed5542994d76dcce90` — **constraint_or_hop_omission** (Bỏ sót điều kiện / thiếu bước suy luận (0 < evidence_recall < 1))
- **Câu hỏi**: Are William James and Bret Easton Ellis both screenwriters?
- **Đáp án chuẩn**: `['no']` | **Dự đoán**: `unknown` (F1=0.00)
- **Gold docs**: `['William James', 'Bret Easton Ellis']` | **Context docs**: `['Bret Easton Ellis', 'The Informers', 'Imperial Bedrooms', 'The Informers (2008 film)', 'Patrick Bateman']`

### 13. `5abd05e655429965836004f1` — **constraint_or_hop_omission** (Bỏ sót điều kiện / thiếu bước suy luận (0 < evidence_recall < 1))
- **Câu hỏi**: What was the companion piece that Poe's brother published?
- **Đáp án chuẩn**: `['"The Whalestoe Letters"']` | **Dự đoán**: `House of Leaves` (F1=0.00)
- **Gold docs**: `['Haunted (Poe album)', 'House of Leaves']` | **Context docs**: `['A Predicament', 'Haunted (Poe album)', 'Uncle Samuel', 'The Picture of Dorian Gray', 'Dorian Gray (character)', 'A Portrait of Dorian Gray', 'The Picture of Dorian Gray (1910 film)', 'The Picture of Dorian Gray (1945 film)', 'Dorian Gray (disambiguation)', 'Dorian Gray (1970 film)', 'El retrato de Dorian Gray', 'The Picture of Dorian Gray (1917 film)']`

### 14. `5a7730015542994aec3b7210` — **constraint_or_hop_omission** (Bỏ sót điều kiện / thiếu bước suy luận (0 < evidence_recall < 1))
- **Câu hỏi**: Which TV series, written by the creators of Robocalypse, is set in Bikini Bottom?
- **Đáp án chuẩn**: `['SpongeBob SquarePants']` | **Dự đoán**: `unknown` (F1=0.00)
- **Gold docs**: `['Robocalypse', 'SpongeBob SquarePants']` | **Context docs**: `['List of SpongeBob SquarePants episodes', 'Legends of Bikini Bottom', 'Rock Bottom (SpongeBob SquarePants)', 'SpongeBob SquarePants: Battle for Bikini Bottom', "SpongeBob, You're Fired", 'SpongeBob SquarePants']`

### 15. `5ac308135542990b17b154f4` — **generation_or_hallucination** (Truy hồi đủ bằng chứng (evidence_all = 1) nhưng LLM trả lời sai / ảo giác)
- **Câu hỏi**: Christopher I of Denmark succeeded his brother, who was king during what period?
- **Đáp án chuẩn**: `['1241 until his death in 1250']` | **Dự đoán**: `1252` (F1=0.00)
- **Gold docs**: `['Christopher I of Denmark', 'Eric IV of Denmark']` | **Context docs**: `['Christopher I of Denmark', 'Eric IV of Denmark', 'Eric III of Denmark', 'Harald II of Denmark', 'Eric II of Denmark']`

### 16. `5ab741005542992aa3b8c800` — **generation_or_hallucination** (Truy hồi đủ bằng chứng (evidence_all = 1) nhưng LLM trả lời sai / ảo giác)
- **Câu hỏi**: Dan Hurley is the brother of which head coach of Arizona State's men's basketball team?
- **Đáp án chuẩn**: `['Robert Matthew Hurley']` | **Dự đoán**: `Bobby Hurley` (F1=0.40)
- **Gold docs**: `['Dan Hurley', 'Bobby Hurley']` | **Context docs**: `['Bobby Hurley', 'Dan Hurley', 'Bob Hurley', 'Nate Oats', 'Tim Esmay']`

### 17. `5abb17e75542996cc5e49fa2` — **generation_or_hallucination** (Truy hồi đủ bằng chứng (evidence_all = 1) nhưng LLM trả lời sai / ảo giác)
- **Câu hỏi**: What city is the the Iranian Airlines involved in the 1993 Tehran mid-air collision based out of?
- **Đáp án chuẩn**: `['Tehran, Iran']` | **Dự đoán**: `unknown` (F1=0.00)
- **Gold docs**: `['1993 Tehran mid-air collision', 'Iran Air Tours']` | **Context docs**: `['1993 Tehran mid-air collision', 'Charkhi Dadri mid-air collision', '1993 Auckland mid-air collision', 'Iran Air Tours', 'Stepanakert Airport', 'Bukovyna Airlines', 'Air Wisconsin', '1955 Cincinnati mid-air collision']`

### 18. `5abe4fd95542991f6610613d` — **constraint_or_hop_omission** (Bỏ sót điều kiện / thiếu bước suy luận (0 < evidence_recall < 1))
- **Câu hỏi**: Swingin' Down Yonder is the first full-length, 12-inch album recorded by a singer known by what nickname?
- **Đáp án chuẩn**: `['"King of Cool"']` | **Dự đoán**: `Dean Martin` (F1=0.00)
- **Gold docs**: `["Swingin' Down Yonder", 'Dean Martin']` | **Context docs**: `["Swingin' Down Yonder", 'Dean Martin Sings', 'The Annie Lennox Collection', 'Pattern of My Life', 'Billy Idol', 'Skylar Spence']`

### 19. `5ae39e9c5542990afbd1e195` — **constraint_or_hop_omission** (Bỏ sót điều kiện / thiếu bước suy luận (0 < evidence_recall < 1))
- **Câu hỏi**: Wangaratta Wahine, an album featuring the work of an Australian Living Treasure, was recorded by what band?
- **Đáp án chuẩn**: `['The Captain Matchbox Whoopee Band']` | **Dự đoán**: `unknown` (F1=0.00)
- **Gold docs**: `['Wangaratta Wahine', 'Michael Leunig']` | **Context docs**: `['Wangaratta Wahine', 'Mavis Taylor', 'Bill Scott (author)', 'Mum Shirl', 'Maria Redaelli', 'Mabel May', 'Australia (Gyroscope song)', 'Bloodstained Endurance']`

### 20. `5ade7fa3554299728e26c727` — **constraint_or_hop_omission** (Bỏ sót điều kiện / thiếu bước suy luận (0 < evidence_recall < 1))
- **Câu hỏi**: what is the english name of Émile Verdets editorial?
- **Đáp án chuẩn**: `['Annals of Chemistry and of Physics']` | **Dự đoán**: `Annales de chimie et de physique` (F1=0.00)
- **Gold docs**: `['Émile Verdet', 'Annales de chimie et de physique']` | **Context docs**: `['Émile Verdet', 'Index of Middle English Verse', 'Cult MTL', 'Élan vital', 'Days of Wonder', 'Francis Tresham (game designer)', 'Elfenland', 'Tsuro', 'San Marco (board game)']`

## Phương pháp: `raptor_traversal` (242/300 câu F1 < 0.5)

### 1. `5abdff775542993f32c2a082` — **constraint_or_hop_omission** (Bỏ sót điều kiện / thiếu bước suy luận (0 < evidence_recall < 1))
- **Câu hỏi**: At what theater is the composer and lyricist for the musical Big Fish a residential artist?
- **Đáp án chuẩn**: `['Ars Nova Theater']` | **Dự đoán**: `unknown` (F1=0.00)
- **Gold docs**: `['Big Fish (musical)', 'Andrew Lippa']` | **Context docs**: `['Andrew Lippa', 'Charlie Albright', 'Fred Hersch', 'Monica Lynn', 'Vladimir Ashkenazy', 'George Lynn (composer)', 'Nadezhda Dukstulskaite', 'David M. Arden', 'Nate Butler', 'Jeremy Lewis', 'Marisha Chamberlin', 'Tionne Watkins', 'Annie Lennox', 'Zach Crowell', 'Paul Soniat', 'Skip Bolen', 'Michel Lemieux', 'Jane Henschel', 'St. Beauty', 'Ron Bechet', 'Anna Aglatova', 'Doreen Ketchens', 'Anna Graceman', 'Liao Changyong', 'RaVaughn', 'Cherushii', 'Andrea Carroll (soprano)', 'Lisa Lopes', 'Norine Burgess', 'Ao Li', 'Adrienne Bailon', 'Anna Nechaeva', 'Robin Wilson (eco-designer)', 'Andrea Robinson (singer)', 'Rachel Willis-Sørensen', 'Janet Williams (soprano)', 'Joseph Calleja', 'Barbara Frittoli', 'Odell Borg', 'Guanqun Yu', 'TLC (group)', 'Antje Boetius', 'Bogdan Volkov', 'Kenneth Hess', 'Jaclyn Stapp', 'Maria Katzarava', 'Rochelle Buffenstein', 'Marie-Josée Lord', 'Richard W. Aldrich', 'Jane Rhodes', 'Rita Fornia', 'Alan Kamil', 'Ric Weiland', 'Daniel Mills (biologist)', 'Operalia, The World Opera Competition', 'Sonya Yoncheva', 'Pedram Hamrah', 'François Englert', 'R U the Girl', 'Steven K. Galson', 'David M. Sever', 'William McGinnis', 'Rolf M. Zinkernagel', 'Peter C. Doherty', 'David Snowdon', 'The Cheetah Girls (group)', 'List of Nobel laureates in Physiology or Medicine', 'Lawrence A. Gordon', 'Ekhard Salje']`

### 2. `5a7b9fac554299294a54aa2f` — **wrong_distractor** (Truy hồi nhầm tài liệu nhiễu (không có tài liệu vàng))
- **Câu hỏi**: Of Mehran University of Engineering and Technology or University of Debrecen which is in Pakistan?
- **Đáp án chuẩn**: `['Mehran University of Engineering and Technology']` | **Dự đoán**: `unknown` (F1=0.00)
- **Gold docs**: `['Mehran University of Engineering and Technology', 'University of Debrecen']` | **Context docs**: `['T. Muthuraj', 'Deewana (1992 film)', 'Mahesh Manjrekar', 'Jalwa Four 2 Ka 1', 'Game (2016 film)', 'Baltasar Breki Samper', 'City of Gold (2010 film)', 'Viruddh... Family Comes First', 'Saurav Gurjar', 'Snegithiye', 'Loveleen Tandan', 'Vedham Pudhithu', 'Sivannarayana Naripeddi', 'Shajoon Kariyal', 'N. T. Rama Rao Jr. filmography', 'Palace of Music (Miskolc)', 'Béla Bartók Music High School', 'Adam František Kollár', 'Béla Bartók', 'Moina Mathers', 'Maria Theresa (disambiguation)', 'Maria Theresa thaler', 'String Quartet No. 6 (Bartók)', 'List of compositions by Béla Bartók', 'List of string quartets by Béla Bartók', 'Alfred von Arneth', 'H. L. Mencken', 'Maurice Browne', 'Suite, Op. 14 (Bartók)', 'Gertrud Dahlgren', 'Zorian Quartet', 'Helmuth von Moltke the Younger', 'Thomas Merton', 'Bernhard Bötel', 'Elizabeth Taylor', 'Benjamin Franklin Reinhart', 'Academy Honorary Award', 'Rolf Dahlgren', 'W. Somerset Maugham', 'J. M. Barrie', 'Jack Gelber', 'Reynold A. Nicholson', 'Gottlieb Muffat', 'Michel Foucault', 'Henri Bergson', 'List of works about Thomas Merton', 'Maria Theresa of Austria (1801–1855)', 'Eugène Ionesco', 'Maximus of Tyre', 'Timeline of Mary Wollstonecraft', 'Triple Crown of Acting', 'Edward Albee', 'Three Tall Women', 'Giovanni Battista Agucchi', 'Otto Struve', 'William James', 'The Age of Louis XIV', 'Krupp Diamond', 'Edward F. Albee Foundation', 'Reed A. Albee', 'Brendan Grace', 'Mugihito', 'Mark Benton', 'Adel Ferdosipour', 'David Fincher', "M'fundo Morrison", 'Kenny Ortega', 'Rick Carter', 'Melbourne Underground Film Festival', 'Shamal Sabri', 'Reza Parsa', 'Baltasar Kormákur', 'The Corridor (2013 film)', 'Steve McQueen (director)', 'See You in Magic', 'Reza Mirkarimi', 'Robin Chalk', 'Peter Jackson', 'Faridur Reza Sagar', 'Voice of Silence (2013 film)', 'Rob Bottin', 'Pedro González (humorist)', 'Danny Boyle', 'Stephen Frears', 'Kurt Voss', 'Geoffrey Rush', 'Micom Film and TV Productions', 'David O. Russell', 'Dean Winchester', 'Tommy Knight', 'Steve Rash', 'Josh Charles', 'John Altman (actor)', 'Jonathan Routh', 'Fabien Morel', 'Identity management theory', 'Leonid Khachiyan', 'Theodor von Heuglin', 'Impression management', 'Eugene Dynkin', 'A¹ homotopy theory', 'Hermann Knoblauch', 'Open information extraction', 'Dramaturgy (sociology)', 'Dynkin diagram', 'The Presentation of Self in Everyday Life', 'Jean-Loup Puget', 'Dynkin system', 'Vladimir Voevodsky', 'Founder effect', 'Hermann Brunn', 'Total institution', 'Identity Performance', 'Smiley face murder theory', 'Statistical inference', 'Hermann von Thile', 'Lobachevsky (song)', 'H topology', 'Lobachevsky Prize', 'Nikolai Lobachevsky', 'Doob–Dynkin lemma', 'Karl Hermann Frank', 'Ray Birdwhistell', 'National Review Board', "Dynkin's formula", 'Norm residue isomorphism theorem', 'Karl Helm', 'Hermann Wichelhaus']`

### 3. `5a729fa15542994cef4bc397` — **wrong_distractor** (Truy hồi nhầm tài liệu nhiễu (không có tài liệu vàng))
- **Câu hỏi**: Which movie came out first, "Bambi" or "Underdog"?
- **Đáp án chuẩn**: `['Bambi']` | **Dự đoán**: `unknown` (F1=0.00)
- **Gold docs**: `['Underdog (film)', 'Bambi']` | **Context docs**: `['Melbourne Underground Film Festival', 'The Sea Beast', 'Lady Tubbs', 'The Flapper', 'The Big Brain', 'Contraband (1925 film)', 'The Happy Ending (1931 film)', 'General Crack', 'Thrill of a Lifetime (film)', 'The Personality Kid', 'Shooting Straight', 'The Love Thrill', 'Scenes from Under Childhood', 'Welcome to Nollywood']`

### 4. `5a7220f055429971e9dc92ac` — **generation_or_hallucination** (Truy hồi đủ bằng chứng (evidence_all = 1) nhưng LLM trả lời sai / ảo giác)
- **Câu hỏi**: What was the Volvo S70 essentially modeled after and was the first all wheel drive Volvo?
- **Đáp án chuẩn**: `['Volvo 850']` | **Dự đoán**: `850 saloon; yes` (F1=0.40)
- **Gold docs**: `['Volvo S70', 'Volvo 850']` | **Context docs**: `['Volvo P80 platform', 'Volvo 850', 'Volvo S70', 'Volvo S90', 'Volvo S40', 'Volvo V50', 'Toyota Mark II Blit', 'Volvo 480', 'Volvo 300 Series', 'Volvo 440/460', 'Volvo SI6 engine', 'Volvo 164', 'Volvo Halifax Assembly', 'Volvo B6F', 'Volvo Car Gent']`

### 5. `5ac283f7554299677310254a` — **generation_or_hallucination** (Truy hồi đủ bằng chứng (evidence_all = 1) nhưng LLM trả lời sai / ảo giác)
- **Câu hỏi**: Is Baiyin or Xinghua, Jiangsu a county-level city?
- **Đáp án chuẩn**: `['Xinghua () is a county-level city']` | **Dự đoán**: `Xinghua, Jiangsu` (F1=0.33)
- **Gold docs**: `['Baiyin', 'Xinghua, Jiangsu']` | **Context docs**: `['Baiyin', 'Xinghua, Jiangsu', 'Baiyin District', 'Jiangyin dialect', 'Changshu', 'Water Forest (Xinghua)', 'Yandang Mountains', 'Xia Yunyi', 'Changle District', 'Xingcheng', 'Hechen', 'Longkou', 'Pungdo', "The Nan'ao General Headquarters", 'Hanzhong University']`

### 6. `5a8efba955429918e830d173` — **wrong_distractor** (Truy hồi nhầm tài liệu nhiễu (không có tài liệu vàng))
- **Câu hỏi**: Who was the narrator of the 26-episode series which featured the British national museum organization with branches at five locations in England?
- **Đáp án chuẩn**: `['Michael Redgrave']` | **Dự đoán**: `unknown` (F1=0.00)
- **Gold docs**: `['The Great War (documentary)', 'Imperial War Museum']` | **Context docs**: `['John Hay Whitney', 'Gertrude Vanderbilt Whitney', 'Ross Winans', 'Whitney family', 'Wickliffe Draper', 'Lichfield Cathedral', 'Museo Nazionale di San Marco', 'Napoleon LeBrun', 'Woolworth Building', 'Gwyn Avenue–Bridge Street Historic District', 'Elihu Benjamin Washburne House', 'Abraham M. Radcliffe', '270 Park Avenue', 'San Marco Altarpiece', '245 Park Avenue', 'Charles Andrew Whitney', 'James Scollay Whitney', '90 West Street', 'Transportation Building', '383 Madison Avenue', 'Minster Pool', 'Harry Payne Whitney', 'Park Avenue House', "St Mark's Campanile", "St Mark's Basilica", '655 Park Avenue', 'Wheelock Whitney', 'Porta San Marco, Siena', 'Dwight D. Eisenhower', 'Kenneth Anderson (British Army officer)', 'George G. Finch', 'Jan Breytenbach', 'Ewen Cameron Bruce', 'Schlieffen Plan', 'Gheorghe Tătărescu', 'Joseph R. Anderson', 'Franz Halder', 'Special Air Service', 'Rudolf Plajner', 'Myron F. Diduryk', 'Treaties of Reichenbach (1813)', 'Kashiram Thapa', 'Jin Shuren', 'Second World', 'Russian Protective Corps', 'South German Offensive', 'Ludwig Beck', 'Orlov let', 'German General Staff', 'Curzon Line', 'Pavel Pappengut', 'Battle of Attu', 'Battle of Saipan', 'John F. Anderson', 'Pablo Carballo', 'Battle of Manila (1574)', 'Battle of Bataan', "General Staff of the Vietnam People's Army", 'Battle of Dawan Cheng', 'Serbia in the Balkan Wars', 'Generalissimus of the Soviet Union', 'Corporal', 'Battle of Kuwait International Airport', 'Field marshal', 'General Campaign Star', 'Kresy', 'Battle of Manila (1898)', 'Giretsu Kuteitai', 'Warsaw Pact', 'Podporucznik', 'Battle of Tarawa', 'Battle of Manila (1945)', 'List of Generalobersts', 'Flight and expulsion of Germans (1944–50)', 'Obergruppenführer', 'Eighteenth government of Israel', 'Löjtnant', 'Cuerpo de Fuerzas Especiales', 'Eastern Bloc', 'Joint Special Operations Command (Jordan)', 'Hector Fautario', 'Chonsa', 'Special Metropolitan City roads of Seoul', '1º Compañía de Comandos &quot;Iquique&quot;', 'Chief of the General Staff (Ukraine)', 'List of Soviet and Eastern Bloc defectors', 'Special Operations Force (Singapore)', 'Teodoro Waldner', 'South America air forces maneuvers', 'Servicio de Inteligencia de la Fuerza Aérea', 'Argentine Air Force Mobile Field Hospital', 'Polish Armed Forces in the East (1914–20)', 'Special Forces Regiment (Airborne)', 'Argentine Air Force', 'Gordon Burns']`

### 7. `5a80b322554299485f5986c8` — **wrong_distractor** (Truy hồi nhầm tài liệu nhiễu (không có tài liệu vàng))
- **Câu hỏi**: The twenty-first season of South Park was entitled "White People Renovating Houses" is which episode of the series overall?
- **Đáp án chuẩn**: `['278th episode']` | **Dự đoán**: `unknown` (F1=0.00)
- **Gold docs**: `['White People Renovating Houses', 'South Park (season 21)']` | **Context docs**: `['Dunston Checks In', 'Underdog (film)', 'The Cat in the Hat (film)', 'The Apple Dumpling Gang (film)', 'The Apple Dumpling Gang Rides Again', 'The Sasquatch Gang', 'Unbreakable (film)', 'Heavenly Creatures', 'Kim Johnston Ulrich', 'Short Cuts (film)', 'Everest (2015 film)', 'Straw Dogs (2011 film)', 'Josann McGibbon', 'The Whole Nine Yards (film)', 'The Skydivers', 'Mercury Rising', 'Ebenezer (film)', 'Cop Out (2010 film)', 'A Walk in the Woods (film)', 'A Christmas Carol (2009 film)', 'Scrooge (1935 film)', 'Dylan Everett', 'Lay the Favorite', 'Kate Winslet filmography', 'Peter Elliott (actor)', 'Betty Ann Davies', 'The Snake Woman', 'Chicken Every Sunday', 'The Picture of Dorian Gray', "The 'Burbs", "Scrooge, or, Marley's Ghost", 'Curtain Up', 'Mr. Fezziwig', 'El retrato de Dorian Gray', 'Unglassed Windows Cast a Terrible Reflection', 'Scrooge (1951 film)', 'In Country', 'Striking Distance', 'The Pelican Brief (film)', 'A Portrait of Dorian Gray', 'Cate Blanchett', 'Dorian Gray (1970 film)', 'Trio (film)', 'The Ipcress File (film)', 'The Drop Kick', 'The Picture of Dorian Gray (1945 film)', "Doctor Blood's Coffin", 'Presumed Innocent (film)', 'Dorian Gray (character)', 'On the Broad Stairway', 'The Diamond Crown', "Bab's Matinee Idol", 'The Beloved Rogue', "Bab's Burglar", 'Smith!', 'Scrooge (1913 film)', "Bab's Diary", 'Campus Confessions', 'Chicken Ranch (film)', 'Bush Christmas (1947 film)', "The Farmer's Curst Wife", 'Little Fauss and Big Halsy', 'The Death Dance (film)', 'The Picture of Dorian Gray (1910 film)', 'Interim (film)', 'The Picture of Dorian Gray (1917 film)', "A Woman's Triumph", "Cat's Cradle (film)", 'Dorian Gray (disambiguation)', 'Caprice (1913 film)']`

### 8. `5a83b1e75542990548d0b220` — **wrong_distractor** (Truy hồi nhầm tài liệu nhiễu (không có tài liệu vàng))
- **Câu hỏi**: Worker: What professional title to both Christopher Nolan and Paul Schrader boast?
- **Đáp án chuẩn**: `['screenwriter']` | **Dự đoán**: `unknown` (F1=0.00)
- **Gold docs**: `['Christopher Nolan', 'Paul Schrader']` | **Context docs**: `['Til Schweiger', 'Alfonso Cuarón', 'Wolfgang Becker', 'Mauritz Stiller', 'Elmer Clifton', 'Noel M. Smith', 'Ralph Smart', 'Monty Banks', 'George Seaton', 'J. Searle Dawley', 'Charlie Albright', 'Monica Lynn', 'David M. Arden', 'Vladimir Ashkenazy', 'Fred Hersch', 'George Lynn (composer)', 'Andrew Lippa', 'Nadezhda Dukstulskaite', 'Robert Calder (writer)', 'Danny Boyle', 'Steve McQueen (director)', "M'fundo Morrison", 'David Fincher', 'Stephen Frears', 'Robin Chalk', 'Rob Bottin', 'Lloyd Shearer', 'Nate Butler', 'Earl of Norbury', 'Thomas Friedman', 'Josh Charles', 'Tommy Knight', 'List of Nobel laureates in Physiology or Medicine', 'Academy Honorary Award', 'Lonely Planet (play)', 'David Snowdon', 'Baltasar Kormákur', 'Stanley Bing', 'Paul Scott (novelist)', 'Patrick Bateman', 'Rick Carter', 'Loveleen Tandan', 'Geoffrey Rush', 'Triple Crown of Acting', 'Donald Allen', 'Peter Jackson', 'Mark Benton', 'Richard W. Aldrich', 'Niccolò Barbieri', 'A Christmas Carol', 'Melbourne Underground Film Festival', 'Marisha Chamberlin', 'Adel Ferdosipour', 'Mahesh Manjrekar', 'Steven K. Galson', 'Paul Soniat', 'David O. Russell', 'Czesław Miłosz', 'Jack Gelber', 'Edward Fitzgerald (barrister)', 'The Padlock', 'Leonard Cohen', 'City of Gold (2010 film)', 'Samuel Eliot Morison', "Commedia dell'arte", 'Identity management theory', 'Amal Clooney', 'Paul Heyse', 'Baltasar Breki Samper', 'Lawrence A. Gordon', 'The Informers', 'Rachel Willis-Sørensen', 'Philip K. Dick', 'Bill Martin Jr.', 'Lydia Davis', 'William Arthur Irwin', 'Impression management', 'John Altman (actor)', 'Peter C. Doherty', 'François Englert', 'Baron Plunket', 'Dramaturgy (sociology)', 'Stanislav Kostka Neumann', 'Edward Albee', 'T. Muthuraj', 'Melania Trump', 'National Review Board', 'Benjamin Britten', 'Steven Zwicker', 'Kurt Voss', 'Pedram Hamrah', 'Bret Easton Ellis', "Tartaglia (commedia dell'arte)", 'W. Somerset Maugham', 'The Killer (play)', 'Game (2016 film)', 'Jaclyn Stapp', 'Pagliacci', 'Lewis Nicola', 'Jonathan Routh', 'Reza Parsa', 'Rochelle Buffenstein', 'Skip Bolen', 'Operalia, The World Opera Competition', 'Erving Goffman', 'The Corridor (2013 film)', 'Ron Bechet', 'Elizabeth Taylor', 'Pierrot lunaire (book)', 'Brendan Grace', 'Earl Cowper', 'Shahram Taghavi', 'Shajoon Kariyal', 'Paul Clyne', 'Michel Lemieux', 'The New Tenant', 'Maurice Browne', 'See You in Magic', 'Liao Changyong', 'Odell Borg', 'Pedro González (humorist)', 'Andrea Carroll (soprano)', 'Total institution', 'The Presentation of Self in Everyday Life', 'Robert Pinsky', 'David M. Sever', 'Alan Kamil', 'Pedrolino', 'The Captive Mind', 'Tionne Watkins', 'Annie Lennox', 'Jack Shoemaker', 'Zach Crowell', 'Kenny Ortega', 'J. M. Barrie', 'Armand Castelmary', 'Oswalt Kolle', 'Nalini Prava Deka', 'Frances Liardet', 'Harlequin', 'Moina Mathers', 'Shamal Sabri', 'A Predicament', 'Kenneth Hess', 'Imperial Bedrooms', 'Ric Weiland', 'Arabian Nights and Days', 'Vedham Pudhithu', 'TLC (group)', 'Steve Rash', 'List of current United States first spouses', 'Amongst Women', 'Reza Mirkarimi', 'Junk Mail (book)', 'John McGahern', 'Viruddh... Family Comes First', 'Jean-Loup Puget', 'Adrienne Bailon', 'Ao Li', 'List of First Ladies of the United States', 'N. T. Rama Rao Jr. filmography', 'Lisa Lopes', 'Michel Foucault', 'Bernhard Bötel', 'Janet Williams (soprano)', 'Jalwa Four 2 Ka 1', 'Saurav Gurjar', 'Rolf M. Zinkernagel', 'Love Birds (musical)', 'Howard Hobbs', 'Faridur Reza Sagar', 'Stanley Elkin', 'Ludvík Kundera', 'Cairo Trilogy', 'List of compositions by Béla Bartók', 'United Pursuit', 'Robin Wilson (eco-designer)', 'Zorian Quartet', 'Founder effect', 'William McGinnis', 'Jaroslav Seifert', 'Open information extraction', 'Sivannarayana Naripeddi', 'Thomas Merton', 'Memoir (John McGahern book)', 'Norm residue isomorphism theorem', 'Irfan', 'Doreen Ketchens', 'Cherushii', 'The Zoo Story', 'Courthouse Place', 'Snegithiye', 'Vasil Bykaŭ', 'Mugihito', 'Mónica Feria Tinta', 'Abdal', 'Lobachevsky Prize', 'Victims of Duty', 'Identity Performance', 'Dean Winchester', 'The Beginning and the End (novel)', 'Maria Theresa thaler', 'Naguib Mahfouz', 'H. L. Mencken', 'List of major opera composers', 'Deewana (1992 film)', 'Columbina', 'Smiley face murder theory', 'Vpered', 'Bill Scott (author)', 'List of string quartets by Béla Bartók', 'Ambroise Thomas', 'Bogdan Volkov', 'Jeremy Lewis', 'The Carp (opera)', 'Ray Birdwhistell', 'Antoni Gołubiew', 'Anna Graceman', 'Adam František Kollár', 'Arthur Cherep-Spiridovich', 'Béla Bartók', 'John Hatton (politician)', 'The Lesson', 'Nicolae Titulescu', 'Lobachevsky (song)', 'William James', 'Joseph Calleja', 'Office of the First Lady of the United States', 'Reed A. Albee', 'Hal Moore', 'Three Tall Women', 'Lunar Park', 'Norine Burgess', 'Fabien Morel', 'Barbara Frittoli', 'Daniel Mills (biologist)', 'David Soares', 'Nikolai Lobachevsky', 'Reynold A. Nicholson', 'Leonid Khachiyan', 'Susan Combs', 'Doob–Dynkin lemma', 'Il cappello di paglia di Firenze', 'Jane Rhodes', 'Sam Chu Lin', 'Verdi, the King of Melody', 'Gilles (stock character)', 'Helmuth von Moltke the Younger', 'Ekhard Salje', 'St. Beauty', 'Judith Richards Hope', 'Micom Film and TV Productions', 'Gheorghe Tătărescu', 'Omid Safi', 'The Age of Louis XIV', 'Anne Lamott', 'RaVaughn', 'Margaret Landon', 'Marie-Josée Lord', 'The Dark (McGahern novel)', 'Paride ed Elena', 'Anna Nechaeva', 'Arlecchino (opera)', 'Economy of Assam', 'The King and I', 'The Spectre Knight', 'Antarah ibn Shaddad', 'Vladimir Voevodsky', 'Howard Fast', 'Voice of Silence (2013 film)', 'String Quartet No. 6 (Bartók)', "Edward Albee's At Home at the Zoo", 'Edward F. Albee Foundation', 'Hermann Knoblauch', 'Anatoly Lunacharsky', 'Bhabananda Deka', 'The Cheetah Girls (group)', 'Orfeo ed Euridice', 'Il Piacere', 'Mohammad-Reza Shafiei Kadkani', 'Il trittico', 'A¹ homotopy theory', 'Maria Katzarava', 'Isabel de los Ángeles Ruano', 'Rolf Dahlgren', 'Hajime Hirota', 'Exit the King', 'Benjamin Franklin Reinhart', 'Lucas Mansion', 'Mabel May', 'Naguib Mahfouz Medal for Literature', 'R U the Girl', 'Big Fish (musical)', 'Suite, Op. 14 (Bartók)', 'Abigail Adams', 'Save the Brahmaputra River', 'Plínio Salgado', 'John Márquez', 'The Consul', 'Eugène Ionesco', 'Krupp Diamond', 'Gottlieb Muffat', 'Giovacchino Forzano', 'Otto Struve', 'Louisa Adams', 'Andrea Robinson (singer)', 'Karl Hermann Frank', 'Jack Bickham', 'Doughty Street Chambers', 'Mum Shirl', 'Henri Bergson', 'Vladimir Semenikhin', 'Antje Boetius', 'Oliveira Lima Library', 'Jaroslav Seifert Prize', 'Timeline of Mary Wollstonecraft', 'Maximus of Tyre', 'Uncle Samuel', 'List of works about Thomas Merton', 'Alfred von Arneth', 'Ovamir Anjum', 'Giuseppe Verdi', 'Masques (Debussy)', 'Hermann von Thile', 'François Genoud', 'Thebes at War', 'Palace of Music (Miskolc)', 'Jane Henschel', 'Finding the Sun', 'Ekaterina Semenikhin', 'Moinuddin Chishti', 'Anna and the King of Siam (film)', 'Anna Harrison', "La Surprise de l'amour", 'Ferdinando Provesi', 'Sufism', 'Martemyan Ryutin', 'Statistical inference', 'Anna Aglatova', 'Hermann Brunn', 'Vladimir Bazarov', 'Doughty Street', 'Giovanni Battista Agucchi', 'H topology', 'Dynkin diagram', 'Mary Elizabeth Bliss', 'Dawud Tai', 'Richard Aldington', 'Gertrud Dahlgren', 'Theodor von Heuglin', 'Maria Redaelli', 'You Fell Victim to a Fateful Struggle', 'Karl Helm', 'Lawrencepur, Punjab, Pakistan', 'Guanqun Yu', 'Teatro Giuseppe Verdi', 'Anna and the King of Siam (novel)', 'Dynkin system', 'Romolo ed Ersilia (Hasse)', 'Siti binti Saad', 'Rita Fornia', 'Suor Angelica', 'Mavis Taylor', "Dynkin's formula", 'Eugene Dynkin', 'Sonya Yoncheva', 'Maria Theresa of Austria (1801–1855)', 'Frank Jackson (Alabama)', 'Goffman (disambiguation)', 'Béla Bartók Music High School', 'Matvey Skobelev', 'A Hidden Treasure', 'Apollinariya Yakubova', 'Sergey Yustinovich Bagotsky', 'Vicki Risch', 'George McKelvey (mayor)', 'Maria Theresa (disambiguation)', 'Aleksandra Sokolovskaya', 'John Anderson (Maine politician)', 'Hermann Wichelhaus', 'Bandi Sailu']`

### 9. `5a7dbc175542995ed0d1666b` — **generation_or_hallucination** (Truy hồi đủ bằng chứng (evidence_all = 1) nhưng LLM trả lời sai / ảo giác)
- **Câu hỏi**: What russian Marxist revolutionary born in 1875 was part of the Vpered organization?
- **Đáp án chuẩn**: `['Anatoly Vasilyevich Lunacharsky']` | **Dự đoán**: `unknown` (F1=0.00)
- **Gold docs**: `['Vpered', 'Anatoly Lunacharsky']` | **Context docs**: `['Vpered', 'Vladimir Bazarov', 'Matvey Skobelev', 'Apollinariya Yakubova', 'Anatoly Lunacharsky', 'Martemyan Ryutin', 'You Fell Victim to a Fateful Struggle', 'Aleksandra Sokolovskaya', 'Sergey Yustinovich Bagotsky', 'Bandi Sailu', 'Vladimir Semenikhin', 'Plínio Salgado', 'Ekaterina Semenikhin', 'Jaroslav Seifert', 'Ludvík Kundera', 'Stanislav Kostka Neumann', 'Steven Zwicker']`

### 10. `5ab7de455542992aa3b8c864` — **constraint_or_hop_omission** (Bỏ sót điều kiện / thiếu bước suy luận (0 < evidence_recall < 1))
- **Câu hỏi**: Janet Williams has performed with an internationally recognized solo pianist whose recordings have earned him five what?
- **Đáp án chuẩn**: `['Grammy awards']` | **Dự đoán**: `unknown` (F1=0.00)
- **Gold docs**: `['Janet Williams (soprano)', 'Vladimir Ashkenazy']` | **Context docs**: `['Vladimir Ashkenazy', 'Fred Hersch', 'Charlie Albright', 'Kaydean', 'Stephan Jenkins', 'Matt Thiessen', 'Brian Karscig', 'Makoto Koshinaka', 'John Reis', 'Vektroid', 'Zhu (musician)', 'List of songs recorded by Myles Kennedy', 'Skylar Spence', 'Kim Tae-yeon discography', 'J. Cole', 'Raleigh Moncrief', 'Howie Klein', 'Mike Mattison', 'Myles Kennedy', 'Rick Froberg', 'Yang Yo-seob', 'Kevin Cadogan', 'Chaka Seisay', 'Obits', 'See You in Magic', 'Lee Donghae', 'List of songs written by Lee Donghae', 'Yang Yo-seob discography', 'Phil Ek', 'Ratatat', 'Eunhyuk', 'Highlight (band)', 'Kim Tae-yeon', 'Cedric Myton', 'A Cry Farewell', 'Park So-yeon (singer)', 'Sunny Day Real Estate', 'As One (musical duo)', 'The Fire Theft', 'List of songs written by Super Junior', 'Third Eye Blind', 'Out of the Vein', 'Bad Acid Trip', 'Blue (Third Eye Blind album)', 'Super Junior', 'List of Super Junior concert tours', 'Candy Chen', 'Rain (Taeyeon song)', 'Third Eye Blind (album)', 'Super Star (S.H.E album)', 'Dick Delicious and The Tasty Testicles', 'Lingdian', 'Hot Snakes', 'Around Us Entertainment', 'Greek Fire (band)', 'Kim Tae-yeon (actress)', 'List of awards and nominations received by Kim Tae-yeon', 'Vib Gyor', 'The First Collage', 'David M. Arden', 'Nadezhda Dukstulskaite', 'George Lynn (composer)', 'Monica Lynn', 'Andrew Lippa']`

### 11. `5ae6152d5542996de7b71b38` — **wrong_distractor** (Truy hồi nhầm tài liệu nhiễu (không có tài liệu vàng))
- **Câu hỏi**: The Cat in the Hat was a comedy film directed by which production designer and director?
- **Đáp án chuẩn**: `['Robert W. "Bo" Welch III']` | **Dự đoán**: `unknown` (F1=0.00)
- **Gold docs**: `['The Cat in the Hat (film)', 'Bo Welch']` | **Context docs**: `['Kurt Voss', 'Felix the Cat', 'Get a Horse!', 'Mickey Mouse', 'Pete (Disney)', 'Catsmeat Potter-Pirbright', 'Donald Duck', 'List of Walt Disney Pictures films', 'Crazy Castle (series)', 'Farmer Al Falfa', 'Vinylmation', 'Simba', 'Danny Boyle', 'Stephen Frears', 'Steve McQueen (director)', 'Steve Rash', 'Geoffrey Rush', 'Melbourne Underground Film Festival']`

### 12. `5ab2958a554299449642c911` — **constraint_or_hop_omission** (Bỏ sót điều kiện / thiếu bước suy luận (0 < evidence_recall < 1))
- **Câu hỏi**: 3:10 to Yuma starred what American actor also known for his role as Hoban Washburne?
- **Đáp án chuẩn**: `['Alan Tudyk']` | **Dự đoán**: `unknown` (F1=0.00)
- **Gold docs**: `['3:10 to Yuma (2007 film)', 'Alan Tudyk']` | **Context docs**: `['Alan Tudyk', 'Paul Newman', 'Alan Young', 'Dave Kneebone', 'Abso Lutely Productions', 'Dan Angel', 'Blinding Edge Pictures', 'Richard Appel', 'Kenny Hotz', 'Ben Queen', 'Everett Greenbaum', 'Zachary Throne', 'Cheech Marin', 'Dennis Fimple', 'Fayard Nicholas', 'Richard Cheese']`

### 13. `5a78d38455429970f5fffd94` — **constraint_or_hop_omission** (Bỏ sót điều kiện / thiếu bước suy luận (0 < evidence_recall < 1))
- **Câu hỏi**: Who is one other client that is represented by the same person that also represents a barrister at Doughty Street Chambers?
- **Đáp án chuẩn**: `['Angelina Jolie']` | **Dự đoán**: `Julian Assange` (F1=0.00)
- **Gold docs**: `['Justin Smith (milliner)', 'Amal Clooney']` | **Context docs**: `['Doughty Street Chambers', 'Doughty Street', 'Courthouse Place', 'United Pursuit', 'Lucas Mansion', 'Amal Clooney', 'Judith Richards Hope', 'Abigail Adams', 'Mary Elizabeth Bliss', 'Melania Trump', 'Louisa Adams', 'List of First Ladies of the United States', 'Office of the First Lady of the United States', 'List of current United States first spouses', 'Vicki Risch', 'Anna Harrison', 'Edward Fitzgerald (barrister)', 'Shahram Taghavi', 'David Soares', 'Mónica Feria Tinta', 'John Hatton (politician)', 'Baron Plunket', 'Susan Combs', 'Howard Hobbs', 'Earl of Norbury', 'Paul Clyne', 'Earl Cowper', 'Hajime Hirota', 'Dawud Tai', 'John Márquez', 'Lawrencepur, Punjab, Pakistan', 'George McKelvey (mayor)', 'Omid Safi', 'Ovamir Anjum', 'Moinuddin Chishti', 'Sufism', 'Abdal', 'Frank Jackson (Alabama)', 'John Anderson (Maine politician)', 'A Hidden Treasure', 'Irfan']`

### 14. `5abe731255429965af743f0e` — **wrong_distractor** (Truy hồi nhầm tài liệu nhiễu (không có tài liệu vàng))
- **Câu hỏi**: What profession does Matt Thiessen and George Thorogood have in common?
- **Đáp án chuẩn**: `['musician']` | **Dự đoán**: `unknown` (F1=0.00)
- **Gold docs**: `['Matt Thiessen', 'George Thorogood']` | **Context docs**: `['Mike Hogan (sportscaster)', 'Ronn Owens', 'Joe Scarborough', 'Morning Joe', 'Sean Hannity', 'Steve Malzberg', 'Coast to Coast AM', 'CNN World News', 'WCBC (AM)', 'Johnny Majors', 'Paul Hornung', 'Terry Baker', 'Frederick M. Ellis', '1997 Tennessee Volunteers football team', '2012 Texas A&amp;M vs. Alabama football game', 'Jack Kaiser', 'Aaron McCreary', 'Rudy Lavik', '1976 NCAA Division I football season', 'Lou Silver', 'Ernie Logan', '1976 Los Angeles Rams season', 'Heisman curse', 'TD Garden', 'Tchavolo Schmitt', 'Til Schweiger', 'Richard Estes', 'Arthur Roberts (editor)', 'Zach Bogosian', 'Our Tune', 'Late-night talk show', 'Tony McCoy', 'Mauritz Stiller', 'Millard Webb', 'Talk radio', 'M. G. Kelly', 'Tinto Brass', 'Gettysburg (2011 film)', 'Mike Babcock', 'Robert Mulligan', 'Goh V Shem', 'Margaret Court', 'George Seaton', 'John Garabedian', 'Scott Dixon (boxer)', 'James Stannage', 'Don Sherwood (DJ)', 'Joey Bishop', 'George Archainbaud', 'Marat Safin', 'David Letterman', 'Luke Stannard', 'Joseph Todaro Jr.', 'Monty Banks', 'Namath: From Beaver Falls to Broadway', 'Korkoro', 'Tony Bonello', 'Marius Urzică', 'List of Jimmy Fallon games and sketches', 'Louis Smith (gymnast)', 'Sports Legends Museum at Camden Yards', 'James Marcello', 'Andre Thysse', 'Trent Alexander-Arnold', 'Ernest Piggott', 'Richard Williams (boxer)', 'Mario Lemieux', 'Reza Badiyi', 'Brett McClure', 'Big Wilson', 'Trasgredire', 'Nate Oats', 'Thomaz Koch', 'John Alexander (footballer, born 1955)', 'Martin Legner', 'Radio personality', 'Cinderella (sports)', '2015 Pan American Games', 'Harry Prowell', 'Nick Powell', 'Camden Yards Sports Complex', 'Bruno Soares', 'Ernests Gulbis', 'Triple Crown College Baseball League', '8½', 'Geronimo (2014 film)', 'Simon Aspelin', "2013–14 Iona Gaels men's basketball team", 'Mario Martinez (painter)', 'Sharon Walraven', 'Bart Cummings', 'Adnan Januzaj', 'Tony Gatlif', 'Max Ophüls', "2014–15 Iona Gaels men's basketball team", '2008 Hypo Group Tennis International – Doubles', 'Alan Crosland', 'Antonio De Carlo', "2015–16 Iona Gaels men's basketball team", "2010–11 Iona Gaels men's basketball team", 'Trinidad and Tobago League Cup', 'Johnny Jack Nounes', 'Tony Harrison (boxer)', "2012–13 Iona Gaels men's basketball team", 'Guy Waters', 'This Is Bing Crosby', 'Diederik Simon', 'Dropout (1970 film)', 'EFL Cup', 'Alfonso Cuarón', 'Daniel Mann', 'Alexander Artemev', 'Gordon Richards', 'Ken Annakin', 'Zion Williamson', 'François-Eudes Chanfrault', 'Andy Irons', 'Fred Winter', 'Gordon Burns', 'Charlotte Hornets', 'New Bedford Bay Sox', 'Jarrett Hurd', 'Congress Street Grounds', 'Salah Abu Seif', "2016–17 Iona Gaels men's basketball team", 'Walter Ward (footballer)', 'Exils', "2011–12 Iona Gaels men's basketball team", 'Ricardo Trêpa', 'Masayoshi Yamamoto', 'Bob Hurley', 'Ralph Smart', 'Arthur Millard', "Australia women's national soccer team", 'Lee–Lin rivalry', '2002 Commonwealth Games', 'Powerlifting at the 2015 Pacific Games', 'Dana Brown', 'David Gold (talk radio host)', 'Latcho Drom', 'Elmer Clifton', 'Tommy Bell (footballer, born 1906)', 'Maher Sabry', 'Porto of My Childhood', '2007 St. Petersburg Open – Doubles', 'Hicham Arazi', '1992 Stanley Cup Finals', 'Lucky Luciano', 'Charlie Ward', 'Password (UK game show)', 'Frank Colacurcio', 'Kavita Tungar', 'British flat racing Champion Jockey', 'Samantha Stosur career statistics', 'Heisman Trophy', '1931 Stanley Cup Finals', 'David Hobbs (basketball)', 'Alain Bonnamie', 'Alice R. Ballard', 'Jebb Fink', 'Noel M. Smith', '1917–18 Toronto Hockey Club season', 'Joris Keizer', 'List of Montreal Canadiens seasons', "2012–13 Wagner Seahawks men's basketball team", "Togo women's national football team", 'A Word in Your Ear', 'Braves Field', '2008 Swedish Open – Doubles', 'Snowboarding at the Winter Olympics', "Nicolas N'Godrela", 'Lines of Wellington', 'Heikki Savolainen (gymnast)', 'Nicole Gordon (badminton)', 'Ioan Silviu Suciu', 'List of Storhamar Dragons seasons', 'Triple Crown Trophy', 'John Wall (basketball)', 'Tim Esmay', 'Jacques Natanson', 'Lelio Marino', 'Turkey Open', 'Frank Eliscu', 'Triple Crown of Surfing', 'John Lindsay (Paralympian)', 'Steve Foster (boxer)', 'Darko Kovačević', 'Lin Brehmer', 'Anker Hagen', 'Maryna Arzamasova', 'All My Life (2008 film)', 'Alfred L. Werker', 'Bobby Hurley', "Marion O'Brien", '2017–18 Wigan Athletic F.C. season', 'Transylvania (film)', 'Gordon Haidy', 'Douro, Faina Fluvial', 'Humberto Leal Garcia', 'Wilton Lines', '1970 French Open', 'Wolfgang Becker', 'List of Olympic medalists in snowboarding', 'South Liverpool F.C.', 'Fiorella Bonicelli', 'List of New Orleans Pelicans head coaches', 'Binocular (horse)', 'German flat racing Champion Jockey', "2014 Rogers Cup – Women's Doubles", 'Alan J. Pakula', "2015–16 Iowa State Cyclones men's basketball team", '1998 Stanley Cup Finals', 'The Hunt (1963 film)', 'History of the National Hockey League', 'The Krypton Factor', 'Jelenin svet', 'Andy Finch', 'Rona Hartner', 'Liu Ailing', 'Army United F.C.', 'Manoel de Oliveira', 'Nicole Strausak', '2013–14 Midlands football leagues (levels 9–10)', 'Khartoum International', 'J. Robert Donnelly Husky Heritage Sports Museum', 'Jelena Janković', 'Montreal Victorias', 'Irish flat racing Champion Jockey', 'Eugenia Golea', 'Roscoe Channing', 'Billy Morgan (footballer, born 1891)', 'Kevin Kelly (boxer)', 'Ahmed Zaki (actor)', '1984 Stanley Cup Finals', 'Vladimir Danilevich', 'John Logan (footballer, born 1912)', 'Il disco volante', 'EAFF E-1 Football Championship', 'Real Sociedad', "1972 French Open – Men's Singles", 'Irish jump racing Champion Jockey', '2012–13 Midlands football leagues (levels 9–10)', 'John Cooper Clarke', 'William McCourty', 'Casimiro de Oliveira', 'The Strange Case of Angelica', 'Quinto Vadi', '2015 Pacific Games', "Men's football at the 2015 Pacific Games", 'Charlie Leatherbarrow', 'Night After Night with Allan Havey', '2008 Wimbledon Championships – Mixed Doubles', 'Ivanovic–Janković rivalry', 'Super High Roller Bowl', "2011 Dubai Tennis Championships – Men's Doubles", 'Dan Hurley', 'Gordon Burns (footballer)', 'Giuseppe Verdi (film)', 'Offshore Festival', '1929–30 British Home Championship', 'Rick Ducommun', 'Anne Tran', 'Australia at the 2015 Pacific Games', 'Sacramento Republic FC', 'La vacanza', 'Basketball at the 2015 Pacific Games', '1500 metres', 'Bidaya wa Nihaya', 'Nedal Hussein', 'Elaine Schreiber', "2012–13 Murray State Racers men's basketball team", 'Bambi Hall', 'Fife Flyers', 'Lippo Hertzka', 'Rossana de los Ríos', 'Springfield Park (Wigan)', '2001 Goodwill Games', '2009 Roger Federer tennis season', 'Mary Chemweno', '2015 Spengler Cup', '2016 Spengler Cup', 'Spencer Park, Queensland', 'Alain Jessua', 'Caster Semenya', 'Noelle Bassi', "2011–12 Wagner Seahawks men's basketball team", 'C.D. Real Sociedad', 'The Devil Came from Akasava', "Charlie O'Connell (roller derby)", '10,000 metres', 'K. M. Binu', 'Carlos Fernandes (tennis)', 'Brian MacLaren', 'Siegmar Ohlemann', 'Valeria Sarmiento', 'Sport Mundi Tournament', 'Irmãos Unidos', "Rhode Island Rams men's basketball", '1983 Stanley Cup Finals', 'Vanuatu national under-23 football team', '2011 Pan American Games', 'Buster Parnell', 'List of Wigan Borough F.C. players', "Papa Murphy's Park", 'Aniki-Bóbó', 'Shirley Clarke', 'Spengler Cup', 'J. Searle Dawley', 'Fermo posta Tinto Brass', "Women's football at the 2015 Pacific Games", 'Stadio del Ghiaccio Gianmario Scola', 'European 10,000m Cup', 'Sanna Abubkheet', 'Geri Donnelly', 'Kiribati at the 2015 Pacific Games', '2012 in Cage Warriors', 'Reef Hawaiian Pro', 'Evelyn Adiru', "FIFA Women's World Cup", '2007–08 Wigan Athletic F.C. season', 'Sinimole Paulose', 'Western Canada Miners', '1978–79 Wigan Athletic F.C. season', 'Dinara Safina career statistics', "Women's Nordic Football Championship", 'Dave Bailey (athlete)', 'Vaillant Arena', 'Equatorial Guinea at the 2016 Summer Olympics', 'HC Davos', 'Ana Ivanovic career statistics', 'EAFF E-1 Football Championship (women)', 'Ross MacKenzie (athlete)', 'Jelena Janković career statistics', '2013–14 Real Sociedad season', '2016 COTIF Tournament', 'Nihat Kahveci', 'José Antonio Santamaría Mikel Vaqueriza', '2006–07 Wigan Athletic F.C. season', "Amelia Lópes O'Neill", '1992 Spengler Cup', '1979–80 Wigan Athletic F.C. season', 'Kiribati national basketball team', 'Nagpur Orangers', 'Nora Rocha', "Gambia women's national football team", 'Real Sociedad Femenino', 'Black Country Rangers F.C.', 'Estadio Nelson Barrera', 'Paul Seelig', 'Erotikon (1920 film)', 'Richard Lund', 'The Saga of Gosta Berling', 'The Blizzard (1923 film)', 'The Conflicts of Life']`

### 15. `5a76c98855429972597f13d0` — **generation_or_hallucination** (Truy hồi đủ bằng chứng (evidence_all = 1) nhưng LLM trả lời sai / ảo giác)
- **Câu hỏi**: Near what ocean does the highway carried by the Long-Allen bridge terminate near?
- **Đáp án chuẩn**: `['the Atlantic Ocean']` | **Dự đoán**: `unknown` (F1=0.00)
- **Gold docs**: `['Long–Allen Bridge (Shreveport)', 'U.S. Route 80']` | **Context docs**: `['Long–Allen Bridge (Shreveport)', 'Outer barrier', 'U.S. Route 80', 'Grand Central Parkway', 'New York State Route 108', 'Ocean To Ocean Bridge', 'Saskatchewan Highway 35', 'Front Range', 'Rocky Creek Bridge No. 01089', 'Brunswick–Altamaha canal', 'Interstate 84 in Oregon', 'Dismal Swamp Canal', 'ALM Flight 980', 'Spanish River Boulevard', 'South Lake Worth Inlet', 'Lake Worth Inlet', 'Susquehanna and Tidewater Canal', 'Pennsylvania Canal (Delaware Division)', 'Old Country Road', 'Miracle Mile (Manhasset)', 'Long Island Electric Railway', 'Texas State Highway 77', 'New Rochelle Harbor (Long Island Sound)', 'Lake Worth Lagoon', 'Bob Hope Airport', 'Great Falls Tectonic Zone', 'Ronkonkoma (LIRR station)', 'Battle of Blue Licks', 'Battle of Malvern Hill', 'Whitewater Canal', 'Low Bridge (song)', 'Battle of Port Republic', 'Longkou', 'US Airways Flight 1549', 'Shanxi–Henan–Shandong Railway', 'Pennsylvania and Ohio Canal', 'Florida State Road 389', 'New York – New Jersey Line War', 'McClellan–Palomar Airport', 'Greater Boston', 'Burbank–Bob Hope Airport station', 'Washington City Canal', 'Lake Worth, Florida', 'Andrews Geyser', 'Nashville Terminal Subdivision', 'Arizona State Route 389', 'Fort Collins–Loveland Municipal Airport', '2001–02 Volvo Ocean Race', "O'Hare International Airport", 'Pennsylvania Route 382', '1965 Carmel mid-air collision', 'Cincinnati and Whitewater Canal Tunnel', 'Port Lambton, Ontario', 'Register Cliff', 'Charles I. D. Looff', 'Boeing Field', 'Aliso Canyon Oil Field', 'Tanjung Layar', 'Beaver and Erie Canal', "Battle of Gaines's Mill", 'Downtown Burbank station', 'Lake Osborne', 'Hyde Park Railroad Station', 'Province of New York', 'New Town Road', 'Flatiron Building', 'Whitewater River (Great Miami River)', 'Floral Park, New York', 'Battle of Cross Keys', 'Tiber Island (District of Columbia)', 'Province of New Jersey', 'Montefiore New Rochelle Hospital', 'G56 Hangzhou–Ruili Expressway', 'Cambridge Springs (Erie Railroad station)', 'Seven Days Battles', 'Air Wisconsin', 'Battle of Aquia Creek', 'Volvo Halifax Assembly', 'Inland Feeder', 'San Gabriel River (Texas)', 'Chesley Sullenberger', 'Deering Oaks', 'Battle of Gettysburg', 'VFA-154', 'Duck Creek Aqueduct', 'JetBlue Flight 292', 'Groom Lake (salt flat)', 'Honda Accord', 'God Save the South', 'VAQ-135', 'Canada under British rule', 'Pungdo', 'RAAF Base Amberley', 'Great Dismal Swamp National Wildlife Refuge', 'Canadian NORAD Region Forward Operating Locations', 'VFA-2', 'Fort Gibson', 'VAQ-138', 'Christchurch Adventure Park', 'Volvo 850', 'Proposed Chicago south suburban airport', 'Park Avenue station (Charlotte)', 'Ronkonkoma, New York', "Dykeman's (NYCRR station)", 'West Indies Federation', 'Dundee Canal', 'List of sunken aircraft carriers', 'Disney California Adventure', 'Dismal Swamp State Park', 'Lake Worth station', '15 Hudson Yards', 'Mohammed Kahn', 'Colne', 'HMS Diomede (D92)', 'Dali–Ruili Railway', 'Ridgefield Park station', 'Walsall', 'Rubin Schron', 'City of New Orleans (train)', 'Electoral district of Bass', 'Frenchman Formation', 'Toland, Pennsylvania', '1993 Auckland mid-air collision', "The Nan'ao General Headquarters", 'Hotlum Glacier', 'White Water Landing (Dorney Park)', '1955 Cincinnati mid-air collision', 'Metropolitan Life Insurance Company Tower', 'Charter colony', 'Boeing Plant 2', 'MiMA (building)', 'British North America Acts', 'Proprietary colony', 'Battle of the Nations (song)', 'Stepanakert Airport', 'Japanese 20mm Cannon Blockhouse', 'U.S. national anthem protests', 'Bishopston, Swansea', 'Hedden Construction Company', 'History of the United States Republican Party', "Savage's Station, Virginia", 'Metropolitan Life North Building', 'Queen Elizabeth-class aircraft carrier', 'Northern Virginia Campaign', 'Fort Harker (Kansas)', 'Tiber Creek', 'Wheeling Island', 'Wallaceton (Chesapeake, Virginia)', 'Line 6, Fuzhou Metro', '1 New York Plaza', 'New Rochelle Walk of Fame', 'Salzkammergut', 'Electoral district of Broken Hill', 'Lee–Lin rivalry', '1948 Northwood mid-air collision', 'Wenling', 'Vilsandi', 'Lake Louisvilla, Louisville', 'General Assembly House', 'Tonopah Test Range', 'Supreme Life Building', 'Battle of Hill 609', 'Quand nos Aïeux brisèrent leurs entraves', 'Daimler AG', 'Rosyth Dockyard', 'Petroleum Building (Midland)', 'Gettysburg National Military Park', 'Erie Canal Lock 52 Complex', 'Boeing EA-18G Growler', 'New Roc City', 'Jamestown Gateway Train Station', 'Bjørnøya, Haram', 'VAQ-209', 'United Airlines Flight 736', 'Volvo FH', 'US Airline Pilots Association', 'The New Canada', 'Luna Park, Schenectady', 'Aspen/Snowmass', 'Bandit (Yomiuriland)', 'Changle District', 'Bob Hope Patriotic Hall', 'Chicago Rockford International Airport', 'Volvo Car Gent', 'Huan River', 'Snowkiting', 'Lewistown, Pennsylvania', 'Yandang Mountains', 'Volvo 480', 'Double cantilever hangar', 'Lake Worth Community High School', 'Kunming Changshui International Airport', 'History of the New Jersey State Constitution', 'List of SEPTA Rapid transit stations', 'Linzhou, Henan', 'HMS Prince of Wales (R09)', '1963 Aeroflot Tupolev Tu-124 Neva river ditching', 'Xingcheng', 'Dafeng District', 'Erie Railroad Depot (Rochester, New York)', '.240 Apex', 'Province of Pennsylvania', 'Câmara de Lobos', 'Riverview, New Brunswick', 'Governance of England', 'Quevedo, Ecuador', 'Volvo P80 platform', 'Wild West Express Coaster', 'Webb Mountain Discovery Zone', 'H-T Ranch', 'Lacona Railroad Station and Depot', 'Toyota Mark II Blit', 'Tom Trana', 'Battle of Funkstown', 'Lyceum Theatre (Park Avenue South)', 'Lingwai Daida', 'Westchester Avenue (NYW&amp;B station)', 'Siege of Cuneo (1691)', 'Manhasset Stable', 'Boeing F/A-18E/F Super Hornet', 'Sønner av Norge', 'Wanding Border Economic Cooperation Zone', 'Tipton', '34th Street (IRT Ninth Avenue Line)', 'FSC Star', 'Pretzel Amusement Ride Company', 'Terra Nova Adventure Park', 'Maryland General Assembly', 'Holland-class submarine', '1993 Tehran mid-air collision', 'Hertzberg Clock (San Antonio)', 'Electoral district of Braidwood', 'Zhangye Ganzhou Airport', 'Stamp Act 1765', 'No. 82 Wing RAAF', 'Charkhi Dadri mid-air collision', 'Juan Gualberto Gómez Airport', 'Fuzhoucheng', 'Tinley Park station', 'Rally China', 'Changshu', 'R9 (New York City Subway car)', 'Volvo S40', 'Giovanola', 'Dongtai', 'Nan, Thailand', 'Leader Trucks', 'Hawaii State Capitol', 'Lake Worth Historical Museum', 'Glenwood Caverns Adventure Park', 'Rachel, Nevada', 'Chushui Experimental School', 'Stamp Act Congress', 'Haleiwa, Hawaii', 'Castle Park (amusement park)', 'Electoral district of Nunawading', 'Hechen', 'Standard Star Building', 'Arbroath Infirmary', 'Volvo 440/460', '2005 Chinese Grand Prix', 'Empire State Railway Museum', 'Polar Bear (locomotive)', 'Saint Nicholas Day', 'Muling', 'Oregon Territorial Legislature', 'Volvo 164', 'St Vincent-class battleship', 'Electoral district of Emerald Hill', 'Ford Five Hundred', 'Alaska Legislature', 'Name of Quebec City', 'Walpole (CDP), Massachusetts', 'Volvo P2 platform', 'Waltzing Matilda', 'Rockford Airfest', 'Prempeh College', 'Lawrence, Nassau County, New York', 'Electoral district of Tullamarine', 'National Advancement Party of Canada', 'Volvo SI6 engine', 'Giovinezza', 'Crystal Mountain (British Columbia)', 'Electoral district of North Eastern Boroughs', 'Ruili Border Economic Cooperation Zone', 'Greentree Stable', 'Volvo 300 Series', 'Duchy of Tridentum', 'Volvo C30', 'Gran i General Consell', 'Ptolemy of Epirus', 'No. 1 Squadron RAAF', 'North Creek Railroad Station', 'Parma Airport', 'Hawaii Senate', 'Ruili', 'Pirate Adventure Park', 'Landmark Forest Adventure Park', 'Tabcorp Park Menangle', 'Liucheng County', 'Karlsøy Church', 'Dainan', 'Du Zheheng', 'British Rail Class 159', 'Mack Rides', 'Hawaii State Legislature', 'Pakenham, Victoria', 'Zhangye West Railway Station', 'Paulding, Mississippi', 'Sita Air Flight 601', 'Bukovyna Airlines', 'Levan of Imereti', 'Dujiangyan City', 'Obertraun', 'British Rail Class 87', 'Degagna', 'Goliath (Rosyth)', 'Leaps and Bounds (playplace)', 'Officer, Victoria', 'Beaconsfield, Victoria', 'Irish measure', 'Dongbei Special Steel', 'Henderson Point, Mississippi', 'F. W. Woolworth Building (Watertown, New York)', 'March on Rome', 'Liujiang District', 'Jiangxia Tidal Power Station', 'Groom Range', 'Zhangye National Geopark', 'Papoose Lake', 'Quebec Legislature', 'Seven Days Confederate order of battle', 'Volvo S90', 'Liuzhou', 'Daniel Boone Native Gardens', 'Alutiiq Museum', 'Sleeper Either Class', 'Australian Public Service', 'Seven Days Union order of battle', 'San Jose, Viga', 'Aboriginal Peoples Party of Canada', 'British Royal Train', 'AEDC Ballistic Range S-3', 'Midland F1 Racing', "Ware's Department Store", 'Shaanxi Automobile Group', 'Constitution of Alberta', 'Biloxi, Mississippi', 'Mu isamaa on minu arm', 'TOGO', 'Loppa Church', 'Street art', 'Type 002 aircraft carrier', 'Politics of Canada', 'Spyker F1', 'Hanzhong University', 'Banlic, Cabuyao', 'Zhangye', 'Pulandian District', 'Discovery Zone', 'Xujiacao Changle Station', 'Suzanne Chun Oakland', 'List of roller coaster rankings', 'Polar Bear (battery-electric locomotive)', 'Rosyth railway station', 'Volvo B6F', 'NS VIRM', 'Volvo S70', 'Xinghua High School', '2017 China Touring Car Championship', 'Trial of Trebonius', 'British Rail Mark 5 (CAF)', 'Jin Shuren', 'Water Forest (Xinghua)', "Nan'an, Fujian", 'Church of the Guanche People', 'Simtek', 'Cacareco', 'List of hoards in Great Britain', 'Missouri Theatre (Columbia, Missouri)', 'Westminster system', 'Taiyang Subdistrict', 'Revolutionary Communist Party of Canada', 'Kaiyuan, Liaoning', 'Rhinoceros Party of Canada (1963–93)', 'Harris Museum', 'Marussia F1', 'Volvo V50', 'Iran Air Tours', 'Zhangye Railway Station', 'Xinghua, Jiangsu', 'Shuangta, Pulandian', 'Jiangyin dialect', 'Imperial War Museum', 'Ezhou', 'Union Township, Clinton County, Ohio', 'Spyker F8-VII', 'Fujian Medical University', 'Estate jewelry', 'Anton Schwarzkopf', 'List of hoards in Ireland', 'Despoina', 'Mubarak Khwaja', 'Ghimpețeni', 'Guanche mummies', 'Kashiram Thapa', 'Qinghe District, Tieling', 'Niu Jingyi', 'Xia Yunyi', 'Kaiyuan West Railway Station', 'Communist Party of Chile', 'Wei Junxing', 'List of word board games', 'Imperial War Museum (disambiguation)', 'Baiyin', 'Chirula, Datia', 'Baiyin District']`

### 16. `5a83041355429966c78a6ae8` — **wrong_distractor** (Truy hồi nhầm tài liệu nhiễu (không có tài liệu vàng))
- **Câu hỏi**: Both Ralph Bakshi and Béla Gaál had what roll in film making?
- **Đáp án chuẩn**: `['film director']` | **Dự đoán**: `unknown` (F1=0.00)
- **Gold docs**: `['Ralph Bakshi', 'Béla Gaál']` | **Context docs**: `['Béla Bartók', 'List of compositions by Béla Bartók', 'Bernhard Bötel', 'List of string quartets by Béla Bartók', 'Academy Honorary Award', 'Palace of Music (Miskolc)', 'String Quartet No. 6 (Bartók)', 'Michel Foucault', 'Béla Bartók Music High School', 'Elizabeth Taylor', 'Jack Gelber', 'Suite, Op. 14 (Bartók)', 'Moina Mathers', 'Maria Theresa thaler', 'Henri Bergson', 'Adam František Kollár', 'Maurice Browne', 'Alfred von Arneth', 'Eugène Ionesco', 'Helmuth von Moltke the Younger', 'Giovanni Battista Agucchi', 'Triple Crown of Acting', 'J. M. Barrie', 'Edward Albee', 'H. L. Mencken', 'Benjamin Franklin Reinhart', 'Zorian Quartet', 'Maria Theresa of Austria (1801–1855)', 'Maria Theresa (disambiguation)', 'W. Somerset Maugham', 'The Age of Louis XIV', 'William James', 'Rolf Dahlgren', 'Reynold A. Nicholson', 'Reed A. Albee', 'Timeline of Mary Wollstonecraft', 'Gottlieb Muffat', 'Krupp Diamond', 'Three Tall Women', 'Thomas Merton', 'Gertrud Dahlgren', 'Maximus of Tyre', 'Edward F. Albee Foundation', 'Otto Struve', 'List of works about Thomas Merton', 'Baltasar Kormákur', 'David Fincher', 'Reza Parsa', 'Shamal Sabri', 'Mahesh Manjrekar', 'Baltasar Breki Samper', 'Steve McQueen (director)', 'Peter Jackson', 'Rob Bottin', 'Geoffrey Rush', 'Melbourne Underground Film Festival', 'T. Muthuraj', 'Rick Carter', 'Vasil Bykaŭ', 'Jalwa Four 2 Ka 1', 'Danny Boyle', 'Gilles (stock character)', 'Jane Henschel', 'Josh Charles', 'Faridur Reza Sagar', "Commedia dell'arte", 'David O. Russell', 'Mark Benton', 'Steve Rash', 'The Corridor (2013 film)', 'Jonathan Routh', 'Jack Bickham', 'Snegithiye', 'Tommy Knight', 'N. T. Rama Rao Jr. filmography', 'Saurav Gurjar', 'Niccolò Barbieri', 'Odell Borg', 'Viruddh... Family Comes First', 'Game (2016 film)', 'Micom Film and TV Productions', 'Harlequin', 'Naguib Mahfouz', 'Vedham Pudhithu', 'Reza Mirkarimi', 'Oswalt Kolle', 'Adel Ferdosipour', 'Verdi, the King of Melody', 'Kurt Voss', 'Stephen Frears', 'Shajoon Kariyal', 'Czesław Miłosz', 'Jaroslav Seifert', 'François Englert', 'Antoni Gołubiew', 'Pagliacci', 'Stanley Bing', 'Dramaturgy (sociology)', 'Vladimir Ashkenazy', 'Kenny Ortega', 'Zach Crowell', 'Nate Butler', 'Rochelle Buffenstein', 'Deewana (1992 film)', 'Abdal', 'The Cheetah Girls (group)', 'Sivannarayana Naripeddi', 'Benjamin Britten', 'Sergey Yustinovich Bagotsky', 'City of Gold (2010 film)', 'Ron Bechet', 'Vpered', 'Loveleen Tandan', 'Fred Hersch', 'Arlecchino (opera)', 'Paul Heyse', 'Anna Nechaeva', 'Karl Hermann Frank', 'Robin Chalk', "Tartaglia (commedia dell'arte)", 'Cherushii', 'Marisha Chamberlin', 'Armand Castelmary', 'Lisa Lopes', 'Nicolae Titulescu', 'Nalini Prava Deka', 'Steven K. Galson', 'Amal Clooney', 'Identity management theory', 'Barbara Frittoli', 'The Captive Mind', 'Gheorghe Tătărescu', 'Masques (Debussy)', 'Giovacchino Forzano', 'Stanislav Kostka Neumann', 'RaVaughn', 'Adrienne Bailon', 'Robert Calder (writer)', 'Anna and the King of Siam (film)', 'Michel Lemieux', 'Anatoly Lunacharsky', 'Philip K. Dick', 'The Presentation of Self in Everyday Life', 'Brendan Grace', 'Nikolai Lobachevsky', 'Patrick Bateman', 'Jack Shoemaker', 'Fabien Morel', 'Skip Bolen', 'Junk Mail (book)', 'Economy of Assam', 'Paul Scott (novelist)', "M'fundo Morrison", 'Voice of Silence (2013 film)', 'Peter C. Doherty', 'Bill Scott (author)', 'The King and I', 'Mugihito', 'Jane Rhodes', 'Leonid Khachiyan', 'Romolo ed Ersilia (Hasse)', 'A Christmas Carol', 'Giuseppe Verdi', 'Operalia, The World Opera Competition', 'The Beginning and the End (novel)', 'Siti binti Saad', 'Donald Allen', 'Ray Birdwhistell', 'François Genoud', 'Love Birds (musical)', 'Nadezhda Dukstulskaite', 'William Arthur Irwin', 'See You in Magic', 'The Carp (opera)', 'Alan Kamil', 'Joseph Calleja', 'List of Nobel laureates in Physiology or Medicine', 'Pedrolino', 'The Killer (play)', 'Hermann Knoblauch', 'United Pursuit', 'Cairo Trilogy', 'Il cappello di paglia di Firenze', 'Lonely Planet (play)', 'Bill Martin Jr.', 'Bhabananda Deka', 'Mabel May', 'Ludvík Kundera', 'Bret Easton Ellis', 'Impression management', 'The Lesson', 'Antje Boetius', 'Norm residue isomorphism theorem', 'Leonard Cohen', 'Teatro Giuseppe Verdi', 'Rolf M. Zinkernagel', 'Memoir (John McGahern book)', 'Courthouse Place', 'Tionne Watkins', 'Paride ed Elena', 'Andrea Robinson (singer)', 'Exit the King', 'Uncle Samuel', 'Lewis Nicola', 'Save the Brahmaputra River', 'Big Fish (musical)', 'National Review Board', 'The Padlock', 'Robert Pinsky', 'List of major opera composers', 'Smiley face murder theory', 'The Informers', 'The New Tenant', 'Hermann von Thile', 'The Consul', 'Ambroise Thomas', 'Bogdan Volkov', 'R U the Girl', 'John Altman (actor)', 'Karl Helm', 'Liao Changyong', 'The Dark (McGahern novel)', 'Kenneth Hess', 'Imperial Bedrooms', 'Shahram Taghavi', 'Ric Weiland', 'Maria Katzarava', 'Richard W. Aldrich', 'Antarah ibn Shaddad', 'David M. Arden', 'Pierrot lunaire (book)', 'Arabian Nights and Days', 'TLC (group)', 'St. Beauty', 'Victims of Duty', 'Lawrence A. Gordon', 'Margaret Landon', 'You Fell Victim to a Fateful Struggle', 'Mónica Feria Tinta', 'Pedram Hamrah', 'Melania Trump', 'Edward Fitzgerald (barrister)', 'Mohammad-Reza Shafiei Kadkani', 'Martemyan Ryutin', 'Ao Li', 'Amongst Women', 'John McGahern', 'Open information extraction', 'Howard Fast', 'Maria Redaelli', 'Anna Aglatova', 'Il trittico', 'Mary Elizabeth Bliss', 'Vicki Risch', 'Erving Goffman', 'Jaroslav Seifert Prize', 'Vladimir Bazarov', 'Annie Lennox', 'Lydia Davis', 'Orfeo ed Euridice', 'Charlie Albright', 'Guanqun Yu', 'Hal Moore', 'A¹ homotopy theory', 'Samuel Eliot Morison', 'Jaclyn Stapp', 'Rachel Willis-Sørensen', 'Stanley Elkin', 'Dean Winchester', 'Omid Safi', 'Founder effect', 'Jean-Loup Puget', "La Surprise de l'amour", 'Lloyd Shearer', 'Il Piacere', 'Total institution', 'Arthur Cherep-Spiridovich', 'The Zoo Story', 'H topology', 'Dawud Tai', 'Bandi Sailu', 'Sufism', 'A Predicament', 'Moinuddin Chishti', 'Ferdinando Provesi', 'Naguib Mahfouz Medal for Literature', 'Rita Fornia', 'Vladimir Semenikhin', 'Vladimir Voevodsky', 'Doob–Dynkin lemma', 'Ovamir Anjum', 'Abigail Adams', 'Howard Hobbs', 'Frank Jackson (Alabama)', 'A Hidden Treasure', 'Identity Performance', 'Lobachevsky Prize', 'Janet Williams (soprano)', 'Andrea Carroll (soprano)', 'Lobachevsky (song)', 'William McGinnis', 'Ekaterina Semenikhin', 'Thebes at War', 'Plínio Salgado', 'Andrew Lippa', 'Irfan', 'Doreen Ketchens', 'Isabel de los Ángeles Ruano', 'George Lynn (composer)', 'Matvey Skobelev', 'Hajime Hirota', 'Columbina', 'Lunar Park', 'Anna Harrison', 'Jeremy Lewis', 'Daniel Mills (biologist)', 'Ekhard Salje', 'Hermann Brunn', 'Pedro González (humorist)', 'Judith Richards Hope', 'Anna Graceman', 'Lawrencepur, Punjab, Pakistan', 'David M. Sever', 'Anna and the King of Siam (novel)', 'Theodor von Heuglin', 'Oliveira Lima Library', 'Eugene Dynkin', 'John Hatton (politician)', 'Hermann Wichelhaus', 'John Márquez', 'Earl Cowper', 'Earl of Norbury', 'Paul Soniat', 'Baron Plunket', 'Thomas Friedman', 'Sam Chu Lin', "Edward Albee's At Home at the Zoo", 'Frances Liardet', 'List of current United States first spouses', 'Mavis Taylor', 'The Spectre Knight', 'Finding the Sun', 'Robin Wilson (eco-designer)', 'Statistical inference', 'Aleksandra Sokolovskaya', 'List of First Ladies of the United States', 'Marie-Josée Lord', "Dynkin's formula", 'Sonya Yoncheva', 'Susan Combs', 'Louisa Adams', 'Steven Zwicker', 'George McKelvey (mayor)', 'Paul Clyne', 'Norine Burgess', 'Monica Lynn', 'Dynkin diagram', 'Doughty Street Chambers', 'Mum Shirl', 'David Soares', 'Lucas Mansion', 'Suor Angelica', 'Apollinariya Yakubova', 'Office of the First Lady of the United States', 'David Snowdon', 'Dynkin system', 'Doughty Street', 'Anne Lamott', 'Goffman (disambiguation)', 'Richard Aldington', 'John Anderson (Maine politician)', 'Nicolas Cage', 'John Bailey (cinematographer)', 'Ken Kwapis', 'Jeff Tremaine', 'Beena Paul', 'Bonnie Bo', 'Keanu Reeves', 'Jon Paul Puno', 'Keanu (disambiguation)']`

### 17. `5a80c79155429938b61421da` — **wrong_distractor** (Truy hồi nhầm tài liệu nhiễu (không có tài liệu vàng))
- **Câu hỏi**: How many seasons has a popular tv show had, in which one of the episodes is called Moho House?
- **Đáp án chuẩn**: `['28']` | **Dự đoán**: `unknown` (F1=0.00)
- **Gold docs**: `['Moho House', 'The Simpsons (season 28)']` | **Context docs**: `["M'fundo Morrison", 'Mugihito', 'See You in Magic', 'Mark Benton', 'Brendan Grace', 'Robin Chalk', 'Tommy Knight', 'Josh Charles', 'Jonathan Routh', 'John Altman (actor)', 'Pedro González (humorist)', 'Dean Winchester', 'Oppenheimer Award', 'Soap Opera Digest Award for Hottest Male Star', 'Academy Honorary Award', '2011 Pulitzer Prize', 'Thomas Merton Award', 'Somerset Maugham Award', 'Philip K. Dick Award', 'List of Nobel laureates in Physiology or Medicine', 'Nobel Prize in Literature', 'Nobel Prize in Physics', 'List of Nobel laureates in Chemistry', 'List of female Nobel laureates', 'Gertrud Dahlgren', 'Historical Studies in the Natural Sciences', 'Literary agent', 'Annales de chimie et de physique', 'Jaroslav Seifert Prize', 'Lobachevsky Prize', 'Norwegian Non-Fiction Writers and Translators Association', 'Foo Fighters discography', 'Foo Fighters', 'Alan Tudyk', 'Motown', 'Cheech Marin', 'Poco', 'Sargent House', 'Inamorata (album)', 'Zachary Throne', 'List of songs recorded by Faith No More', 'Jimmy Tatro', 'Songs from the Laundry Room', 'Blinding Edge Pictures', 'Richard Appel', 'Everett Greenbaum', 'Sunny Day Real Estate', 'Richie Furay', 'George Thorogood', '(Theme From) The Monkees', 'Butter 08', 'List of Foo Fighters band members', 'Blitz Kids', 'Haunted (Poe album)', 'Nigel Coan', 'Abso Lutely Productions', 'United Pursuit', 'Billy Corgan', 'La Grange (song)', 'Jonathan Wolfson', 'Badly Drawn Boy discography', '2120 South Michigan Ave.', 'Nicolas Cage', 'Psycho Circus World Tour', 'The Aeroplane Flies High', 'Foo Fighters: Back and Forth', 'SafetySuit', 'Alan Young', 'Randy Scouse Git', 'John Reis', 'Seven (Poco album)', "Saturday's Child", 'Obits', 'Fliper', 'Cynthia Mort', 'Nick Carter (musician)', 'Muzzle (song)', 'The Cold Nose', 'George Thorogood and the Destroyers (album)', 'Dennis Fimple', 'Luton Airport (song)', 'Marcus Birro', 'Inkwell (band)', 'Dave Kneebone', 'Radio Blast', 'Holopaw', 'Range Life (song)', 'List of the Smashing Pumpkins band members', 'Gaahl', 'Makoto Koshinaka', 'Billy Idol', 'Inner Secrets', 'Ralph Bakshi', 'The Colour and the Shape', 'Lilys', 'Awolnation', 'The Husbands', 'Crazy Love Tour', 'Myles Kennedy discography', 'Take Me Home (Jess Moskaluke song)', 'More Hot Rocks (Big Hits &amp; Fazed Cookies)', 'Lee Donghae', 'Bodies (Sex Pistols song)', 'Paul Newman', 'Daryl Hall', 'Of Montreal', 'Ben Queen', 'Come Together', 'This Crazy Love', 'Cheetah-licious Christmas', 'Boris the Spider', 'Rick Froberg', 'Mabool', 'Duet All Night Long', 'A Slice of Fried Gold', 'Collective Soul (1995 album)', 'One Cold Night', 'Pagode (music)', 'Where Do You Go (Cher song)', 'Anuthatantrum', '1979 (song)', 'Precollection', 'I Would Like to See You Again', 'Live Acoustic America', 'One on One (song)', 'Micky Dolenz', 'He Will Have His Way', 'My Girlfriend (Relient K song)', 'Tom Rothrock', 'Plastic Fang', 'Vegas Vacation', 'Last Train to Clarksville', 'Kill Hannah', 'Lewis Merenstein', 'Noel Maxam', 'Notorious Lightning &amp; Other Works', 'Dappy', 'Fayard Nicholas', 'Crazy Love (Poco song)', 'Hot Snakes', 'Tear Drop City', 'Badly Drawn Boy', 'Janelle Johnson', 'Bent to Fly', 'Super Star (S.H.E album)', 'List of songs written by Lee Donghae', 'Come from the Heart', 'Dan Angel', 'Crazy Love (Michael Bublé album)', 'Quiet in Heaven/Song of Liberty', "Haven't Met You Yet", 'Kenny Hotz', 'Under an Hour', 'High Octane Cult', 'Melvins', 'Kevin Cadogan', 'Corcovado (song)', 'Peel Sessions (Hot Snakes EP)', 'Bloc Party', 'Christopher Nolan', 'Sick Puppies', 'Collins &amp; Harlan', 'The Hour of Bewilderbeast', 'SWMRS', 'Stephan Jenkins', 'Good Bye Natsuo', 'I Remember You (Brian McKnight album)', 'Dolenz, Jones, Boyce &amp; Hart', 'The Nod', 'James M. Ingram', 'Zeitgeist (The Smashing Pumpkins album)', 'Hot Rocks 1964–1971', 'Hall &amp; Oates', 'The Fire Theft', 'Step by Step (Annie Lennox song)', '2 (Dover album)', 'Escape Tour', 'Cedric Myton', 'Sons of the Desert (band)', 'New World Man', 'Kaydean', 'A Cry Farewell', 'Storytelling (Belle and Sebastian album)', 'Spike Lee', 'My Funny Friend and Me', 'Romeo Nelson', 'The Atomic Mr. Basie', 'Pattern of My Life', 'Jon Hume', 'Thompson Street (album)', 'Vektroid', "Jefferson's Tree of Liberty", 'Did It in a Minute', 'Dean Martin Sings', 'Matt Thiessen', 'Gallo Record Company', 'Myles Kennedy', 'Greatest Hits (Billy Idol album)', 'Souther–Hillman–Furay Band', 'Radford (band)', 'The Hunter (EP)', 'Nitty Gritty Dirt Band', 'Dover (band)', 'Greek Fire (band)', 'Willie and the Hand Jive', 'Live and Loud (Sevendust album)', 'Hollow (Digital Summer album)', 'Super Junior', 'Chaka Seisay', 'Phil Ek', 'Billboard Year-End', 'White Wedding (song)', 'Belle and Sebastian', 'The Highwaymen (country supergroup)', 'Now I Got Worry', 'Candy Chen', 'Last Time Around', 'Live at Winterland 1978 (Avengers album)', 'Prairie School Freakout', 'Way Back (TLC song)', 'Frog Eyes', 'Beatles (song)', 'Hoodlum (soundtrack)', 'Swear It Again', 'I Told You So (Karmin song)', 'One Acoustic Night', '+44 (band)', 'Jon Spencer Blues Explosion', 'List of songs recorded by Myles Kennedy', 'Daron Jones', 'Something to Talk About (Badly Drawn Boy song)', 'Lennon or McCartney', 'The Agents (English band)', 'Single Video Theory', 'Dick Delicious and The Tasty Testicles', 'Highlight (band)', 'Crazy Love: Overwhelmed by a Relentless God', 'Audit in Progress', 'Food Chain (EP)', 'Faith No More', 'Brassy (band)', 'Oh My My (The Monkees song)', 'The Nation Blue', 'Todos Me Miran', "Pickin' Up the Pieces (song)", 'Every Beat of My Heart (song)', 'Brady Seals', 'Idol Songs: 11 of the Best', 'Paramore (album)', 'Danja (record producer)', 'These Hopeful Machines', 'The Thumbs', 'Mexico Espanol Airplay', 'Ideas for Songs', "Mama Don't Get Dressed Up for Nothing", 'Shame (Robbie Williams and Gary Barlow song)', 'Creed (band)', 'Not Richard, But Dick', 'When Your Heart Stops Beating', 'Kim Tae-yeon discography', 'Ghetto Love (Karl Wolf song)', 'World on Fire (Slash song)', 'More George Thorogood and The Destroyers', 'The Annie Lennox Collection', 'Louis XIV (band)', 'Dream (Michael Bublé album)', 'Mercy Killers', 'Super High', 'Superdrag', 'Digital Summer', 'List of songs written by Super Junior', 'Park So-yeon (singer)', 'List of Super Junior concert tours', 'Sleeper (band)', 'Timeless (Jim Ankan Deka album)', 'Howie Klein', 'Forest for the Trees', 'State (magazine)', 'Girl Talk (TLC song)', 'Poco: The Songs of Richie Furay', 'Doug McCombs', 'Bloodstained Endurance', 'Come On (Earl King song)', 'Catfish Haven', 'Rosa Venus', 'The Flowers of Romance (band)', 'De Contrabando', 'The Very Best of Billy Idol: Idolize Yourself', 'The Fader', 'Richard Cheese', 'Collective Soul (2009 album)', "There Ain't No Good Chain Gang", 'Skylar Spence', 'Mike Byrne (musician)', 'Rester vrai', 'American Record Corporation', 'The Phantom Agony', 'Ven Conmigo (song)', 'Bad Acid Trip', 'Janna Allen', 'As One (musical duo)', 'Whatever Comes First (song)', 'Underoath', 'Bo Welch', 'Dirty Dancer', 'Polyrically Uncorrect', 'Running (Evermore song)', 'Basie Meets Bond', 'Anthem for the Underdog', "One O'Clock Jump", 'Bullmoose', 'Light Up the Sky (Yellowcard song)', 'I Get Up', 'Subatomic Sound System', 'Heavy Trash', "Night Is Fallin' in My Heart", 'Cradle of Love (Billy Idol song)', 'Bleed Red', 'For You (Ricky Nelson song)', 'Cosmic Dust (band)', 'Whatever Comes First', 'Around Us Entertainment', 'Various Positions Tour', 'Ex Pistols', 'World on Fire World Tour', 'Far Side Virtual', 'Count Basie', 'Smashing Young Man', 'J. Cole', 'A Reverse Willie Horton', 'Damage (Blues Explosion album)', 'Australia (Gyroscope song)', 'Glen Matlock', 'Martin Degville', 'Count Basie at Newport', 'Jimmy Chamberlin', 'Butterfly (Mariah Carey song)', 'Light Surrounding You', 'Breathing Your Love', 'Emancipation (Prince album)', 'When You Can Fly', 'RPA &amp; The United Nations of Sound', 'Evermore (Evermore album)', 'Ivan Vaughan', 'Eunhyuk', 'Brian Karscig', 'The Badgeman', "Love Can't Wait (Nick Carter song)", 'The Shins', 'Counting the Hours', 'Mike Mattison', 'Lingdian', 'Better Than the Rest', 'Thomas Anders', 'Ferry Cross the Mersey', 'Revolution in the Classroom', 'Carlos Santana', 'Nancy Spungen', 'Dan Regan', 'Devil Came to Me (Dover song)', 'Storm Corrosion (album)', 'Cult MTL', 'Jon Spencer', 'Let Rock Rule Tour', "Maynard Ferguson's Hollywood Party", 'UB40', 'The Secret (Vib Gyor EP)', 'Moondance (magazine)', 'La Trayectoria (Gloria Trevi album)', 'Zhu (musician)', 'Synth-pop', 'Daron Malakian', 'Apocalyptic Love World Tour', 'Dann Hume', 'Dan Bejar', 'After Hours: Unplugged &amp; Rewired', 'Ratatat', 'Chico Hamilton Trio', 'Leave Them Boys Alone', 'Blue (Third Eye Blind album)', 'Kele Okereke', 'The Primitives', 'Eusonia Records', 'Fader Label', 'My Love (Little Texas song)', 'Looking Through Your Eyes', 'Still at Large', 'Progressive country', "Devil's Playground (album)", 'Love and Radiation', 'Aaron Barrett', 'Tabarly (soundtrack)', 'The Barbarian (song)', 'Wolf Alice', "Daddy's Hands (band)", 'Red Star (EP)', 'Todos Los Romances', 'Panic Attack (The Paddingtons song)', 'Kiss Me Quiet (song)', 'Allen Klein', "Swingin' Down Yonder", 'SexIs', 'The J. Geils Band', 'Lance Robertson', 'List of heavy metal festivals', 'Backtrack (song)', 'Rebuild (song)', 'Beet (album)', 'Post-grunge', 'Demons (band)', 'Sick Puppies EP', 'Nadine (album)', 'Collective Soul', 'Between the Lines (Evermore song)', 'Love Incredible', 'Greg Davis (musician)', 'Burton C. Bell', 'The Swindle Continues', 'Robin Wilson (musician)', 'Vib Gyor', 'Rod Lurie', 'Industry Giants', 'Entre el Cielo y el Infierno', 'Exterminate! (song)', 'Broken Down: The EP', 'Silent Sigh', 'Travis Barker discography', 'Cardiant', 'Hello, Blue Roses', 'Cyberpunk (album)', 'Billy Idol (album)', 'Low Transit Industries', 'A Cambio de Que', 'The Idols with Sid Vicious', 'The Preytells', 'Ronnie Dunn', 'Gloria Trevi', 'About a Boy (soundtrack)', 'Wangaratta Wahine', 'Exclaim!', 'The Boxer (Kele Okereke album)', 'The West Coast Sound', 'The Dead Milkmen', 'Sid Vicious', 'Bertelsmann Music Group', 'Cecil Gant', 'Count Basie/Sarah Vaughan', 'Charles Brown (musician)', 'The Walt', 'The Truth (Brady Seals album)', 'Another You, Another Me', 'Gerry Marsden', '+44 discography', 'The Famines (band)', 'Bigtop Records', 'Elysia Crampton Presents: Demon City', '1950s in jazz', 'Third Eye Blind (album)', 'Breaking Point (Digital Summer album)', 'Sensualité', 'Kings of Convenience', 'The Leftovers (Australian band)', 'I Remember (AlunaGeorge album)', 'Haitian rock', 'Fallen (Vib Gyor song)', 'Yang Yo-seob', 'The White EP (Vib Gyor EP)', 'Stjórnin', 'Peace, Love, and Country Music', 'Atlantis Music Prize', 'Electric Guitars', "Ryan's Gig Guide", 'Brand X', 'Third Eye Blind', 'Insurgent49', 'Brady Seals (album)', 'Teddy and the Pandas', 'Travis Barker', 'Cause and Effect (Digital Summer album)', 'Nobody Else (CeCe Peniston song)', 'Bicycling (magazine)', 'HMS Queen Elizabeth March', 'Interscope Records', 'Destroyer (band)', 'Kim Tae-yeon (actress)', 'Yang Yo-seob discography', 'Kim Tae-yeon', 'Rain (Taeyeon song)', 'The Gorgeous', 'Onyx (Cornish band)', 'Basie (album)', 'Out of the Vein', 'Ronnie Dunn (album)', 'Hjärtats trakt', 'APB (band)', 'Basie Jazz', 'Raleigh Moncrief', 'Basie on the Beatles', 'Music West Records', "Basie's Beatle Bag", 'Eleventh Dream Day', 'G.a.s. Drummers', 'Audacious (CupcakKe album)', 'Mass Romantic', "Don't Let the Sun Catch You Crying", 'Speedy West', 'Erdem Helvacıoğlu', 'Jazz fusion', 'Amarcord Nino Rota', 'Turning Point (UK band)', 'Whiteout Conditions', 'Don Williams discography', 'Collective Soul 2013 Tour', 'The First Collage', 'Gareth Evans (director)', 'Garrett Hammond', 'List of awards and nominations received by Kim Tae-yeon']`

### 18. `5a75eca555429976ec32bca8` — **wrong_distractor** (Truy hồi nhầm tài liệu nhiễu (không có tài liệu vàng))
- **Câu hỏi**: Which one of the Long Island Herald newspaper chain serves a village in Nassau County, New York with a population of 6,483?
- **Đáp án chuẩn**: `['The Nassau Herald']` | **Dự đoán**: `unknown` (F1=0.00)
- **Gold docs**: `['Nassau Herald', 'Lawrence, Nassau County, New York']` | **Context docs**: `['Miracle Mile (Manhasset)', 'Long Island Electric Railway', 'Standard Star Building', 'Montefiore New Rochelle Hospital', 'Ridgefield Park station', 'Manhasset Stable', 'Ronkonkoma (LIRR station)', 'Hedden Construction Company', 'Rubin Schron', 'Lacona Railroad Station and Depot', 'New Roc City', 'Supreme Life Building', 'North Creek Railroad Station', 'Metropolitan Life Insurance Company Tower', 'Nashville Terminal Subdivision', "Ware's Department Store", 'Flatiron Building', 'Westchester Avenue (NYW&amp;B station)', 'Lyceum Theatre (Park Avenue South)', 'Hyde Park Railroad Station', "Savage's Station, Virginia", 'List of SEPTA Rapid transit stations', 'Metropolitan Life North Building', '15 Hudson Yards', '1 New York Plaza', 'MiMA (building)', "Dykeman's (NYCRR station)", 'Greentree Stable', 'Hertzberg Clock (San Antonio)', '34th Street (IRT Ninth Avenue Line)', 'New Rochelle Walk of Fame', 'Tinley Park station', 'Park Avenue station (Charlotte)', 'R9 (New York City Subway car)', 'Petroleum Building (Midland)', 'F. W. Woolworth Building (Watertown, New York)', 'Missouri Theatre (Columbia, Missouri)', 'Electoral district of Bass', 'Province of New York', 'Electoral district of North Eastern Boroughs', 'Charter colony', 'Electoral district of Broken Hill', 'Province of New Jersey', 'Irish measure', 'Beaconsfield, Victoria', 'Hawaii Senate', 'Maryland General Assembly', 'Suzanne Chun Oakland', 'Officer, Victoria', 'Proprietary colony', 'History of the United States Republican Party', 'Stamp Act Congress', 'Electoral district of Braidwood', 'Alaska Legislature', 'Hawaii State Legislature', 'Pakenham, Victoria', 'Hawaii State Capitol', 'Province of Pennsylvania', 'Electoral district of Nunawading', 'West Indies Federation', 'History of the New Jersey State Constitution', 'National Advancement Party of Canada', 'Stamp Act 1765', 'Electoral district of Emerald Hill', 'The New Canada', 'Aboriginal Peoples Party of Canada', 'Canada under British rule', 'General Assembly House', 'Name of Quebec City', 'Rhinoceros Party of Canada (1963–93)', 'Australian Public Service', 'Gran i General Consell', 'Cacareco', 'Revolutionary Communist Party of Canada', 'Governance of England', 'Oregon Territorial Legislature', 'Electoral district of Tullamarine', 'Quebec Legislature', 'March on Rome', 'British North America Acts', 'Westminster system', 'Communist Party of Chile', 'Constitution of Alberta', 'Politics of Canada', 'Bob Hurley', 'Namath: From Beaver Falls to Broadway', 'New Bedford Bay Sox', 'Dan Hurley', 'Gettysburg (2011 film)', 'Nate Oats', "Rhode Island Rams men's basketball", 'Dana Brown', 'Bobby Hurley', 'Powerlifting at the 2015 Pacific Games', '2015 Pan American Games', 'Trinidad and Tobago League Cup', 'Vanuatu national under-23 football team', 'EFL Cup', "2012–13 Wagner Seahawks men's basketball team", 'Tim Esmay', "2016–17 Iona Gaels men's basketball team", '2011 Pan American Games', 'David Hobbs (basketball)', 'Basketball at the 2015 Pacific Games', '2015 Pacific Games', 'Springfield Park (Wigan)', 'EAFF E-1 Football Championship', 'List of Wigan Borough F.C. players', '2001 Goodwill Games', '2002 Commonwealth Games', 'Kiribati at the 2015 Pacific Games', "2011–12 Wagner Seahawks men's basketball team", "2014–15 Iona Gaels men's basketball team", "2015–16 Iona Gaels men's basketball team", 'Australia at the 2015 Pacific Games', "2015–16 Iowa State Cyclones men's basketball team", "Women's Nordic Football Championship", "Men's football at the 2015 Pacific Games", "2012–13 Iona Gaels men's basketball team", "Women's football at the 2015 Pacific Games", '2012–13 Midlands football leagues (levels 9–10)', "2010–11 Iona Gaels men's basketball team", "2011–12 Iona Gaels men's basketball team", "Australia women's national soccer team", "FIFA Women's World Cup", '2016 COTIF Tournament', "2013–14 Iona Gaels men's basketball team", '2017–18 Wigan Athletic F.C. season', '2012 in Cage Warriors', '2013–14 Midlands football leagues (levels 9–10)', '1978–79 Wigan Athletic F.C. season', '1929–30 British Home Championship', 'Kiribati national basketball team', "2012–13 Murray State Racers men's basketball team", 'European 10,000m Cup', "Togo women's national football team", 'EAFF E-1 Football Championship (women)', "Gambia women's national football team", '2013–14 Real Sociedad season', '1979–80 Wigan Athletic F.C. season', '2006–07 Wigan Athletic F.C. season', '2007–08 Wigan Athletic F.C. season']`

### 19. `5ae5415055429908b63265b7` — **constraint_or_hop_omission** (Bỏ sót điều kiện / thiếu bước suy luận (0 < evidence_recall < 1))
- **Câu hỏi**: Japanese Weekend School of New York has offices in the entertainment complex in what section of New Rochelle?
- **Đáp án chuẩn**: `['Downtown']` | **Dự đoán**: `unknown` (F1=0.00)
- **Gold docs**: `['Japanese Weekend School of New York', 'New Roc City']` | **Context docs**: `['Ronkonkoma (LIRR station)', 'Long Island Electric Railway', 'Tinley Park station', 'List of SEPTA Rapid transit stations', 'Westchester Avenue (NYW&amp;B station)', 'New Roc City', 'Standard Star Building', 'Montefiore New Rochelle Hospital', "Ware's Department Store", '1 New York Plaza', 'New Rochelle Walk of Fame', 'Lyceum Theatre (Park Avenue South)', 'Miracle Mile (Manhasset)', '15 Hudson Yards', 'North Creek Railroad Station', 'MiMA (building)', 'Metropolitan Life North Building', 'Rubin Schron', 'Ridgefield Park station', 'Nashville Terminal Subdivision', '34th Street (IRT Ninth Avenue Line)', 'Metropolitan Life Insurance Company Tower', 'Hedden Construction Company', 'Flatiron Building', 'Park Avenue station (Charlotte)', 'Supreme Life Building', 'Hyde Park Railroad Station', 'Missouri Theatre (Columbia, Missouri)', 'F. W. Woolworth Building (Watertown, New York)', 'Lacona Railroad Station and Depot', "Dykeman's (NYCRR station)", "Savage's Station, Virginia", 'Manhasset Stable', 'R9 (New York City Subway car)', 'Greentree Stable', 'Petroleum Building (Midland)', 'Hertzberg Clock (San Antonio)', 'Japanese 20mm Cannon Blockhouse', 'Lake Louisvilla, Louisville']`

### 20. `5adc020a5542994650320c4c` — **wrong_distractor** (Truy hồi nhầm tài liệu nhiễu (không có tài liệu vàng))
- **Câu hỏi**: Are Jeff Ragsdale and Millard Webb both authors?
- **Đáp án chuẩn**: `['no']` | **Dự đoán**: `unknown` (F1=0.00)
- **Gold docs**: `['Jeff Ragsdale', 'Millard Webb']` | **Context docs**: `['Marge Piercy', 'Barbie Doll (poem)', 'He, She and It', 'Going Down Fast', 'The Apple Dumpling Gang', 'Woman on the Edge of Time', 'Ivan Coyote', 'Vida (novel)', 'When Patty Went to College', 'The Burning Giraffe', 'Oswalt Kolle', 'Vasil Bykaŭ', 'Paul Heyse', 'Robert Pinsky', 'Christopher Evans (author)', 'Matter and Memory', 'William H. Gass', 'Jenny Diski', 'Doris Lessing', 'Time Quintet', 'The Philip K. Dick Reader', 'The Four Winds of Love', 'Anne Perry', 'Élan vital', 'Duration (philosophy)', 'The Father-Thing (collection)', 'Adjustment Team', 'A God in Ruins (novel)', 'The Mold of Yancy', 'A Wind in the Door', 'Time and Free Will', 'Introduction to Metaphysics (Bergson)', 'Digital ecology', 'George Mills (novel)', 'A New Era of Thought', 'The Good Terrorist', 'A Predicament', 'The Man Who Knew Too Much (book)', 'Henny Koch', 'House of Leaves', 'The Days of Perky Pat (collection)', 'Tongan literature', 'Extraterrestrial life', 'Mrs. Ted Bliss', 'Stoner (novel)', 'Doublecross (series)', 'List of works about Thomas Merton', 'Doctor of Philosophy', 'Liberal arts education', 'Jaroslav Seifert', 'Robert Calder (writer)', 'Erving Goffman', 'The Captive Mind', 'Czesław Miłosz', 'John McGahern', 'Vpered', 'W. Somerset Maugham', 'Thomas Friedman', 'Donald Allen', 'Leonard Cohen', 'Lloyd Shearer', 'Antoni Gołubiew', 'Matvey Skobelev', 'Memoir (John McGahern book)', 'Amongst Women', 'Stanislav Kostka Neumann', 'Arthur Cherep-Spiridovich', 'Ludvík Kundera', 'William Arthur Irwin', 'The Dark (McGahern novel)', 'Sergey Yustinovich Bagotsky', 'Apollinariya Yakubova', 'Lewis Nicola', 'Plínio Salgado', 'François Genoud', 'Steven Zwicker', 'Vladimir Bazarov', 'Bandi Sailu', 'Nicolae Titulescu', 'Anatoly Lunacharsky', 'Sam Chu Lin', 'Martemyan Ryutin', 'You Fell Victim to a Fateful Struggle', 'Oliveira Lima Library', 'Gheorghe Tătărescu', 'Aleksandra Sokolovskaya', 'Goffman (disambiguation)', 'Ekaterina Semenikhin', 'Vladimir Semenikhin']`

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

---

## Phân tích lỗi truy hồi bổ sung (`evidence_all < 1`): nhóm `lightrag*`

*(Bảng bổ sung tách riêng các câu thiếu bằng chứng truy hồi `evidence_all < 1` của 4 biến thể LightRAG để đối chiếu với bảng lỗi End-to-End `F1 < 0.5` ở đầu tài liệu.)*

| method | n_total | n_incomplete | missing_evidence | constraint_or_hop_omission | wrong_distractor |
|---|---|---|---|---|---|
| lightrag | 300 | 48 | 0 (0.0%) | 44 (91.7%) | 4 (8.3%) |
| lightrag_naive | 300 | 48 | 0 (0.0%) | 44 (91.7%) | 4 (8.3%) |
| lightrag_local | 300 | 66 | 0 (0.0%) | 58 (87.9%) | 8 (12.1%) |
| lightrag_global | 300 | 195 | 0 (0.0%) | 84 (43.1%) | 111 (56.9%) |

### Phương pháp: `lightrag` (48/300 câu thiếu bằng chứng, `evidence_all < 1`)

#### 1. `5ab56f7a554299637185c59a` (`bridge`) — **constraint_or_hop_omission** (Bỏ sót điều kiện / thiếu bước suy luận (0 < evidence_recall < 1))
- **Câu hỏi**: Not Richard, But Dick was an album by the band formed in what city?
- **Độ phủ truy hồi**: `evidence_recall=0.50`, `mrr=0.25` | **Loại mục ngữ cảnh**: `{'chunk': 10, 'relation': 10, 'entity': 3}`
- **Gold docs**: `['Not Richard, But Dick', 'The Dead Milkmen']` | **Context docs** (`22`): `['Dick Delicious and The Tasty Testicles', 'Of Montreal', 'Bloodstained Endurance', 'The Dead Milkmen', 'Willie and the Hand Jive', 'Radford (band)', 'Radio personality', 'Foo Fighters', 'The Drop Kick', 'Richard Cheese']`

#### 2. `5ade7fa3554299728e26c727` (`bridge`) — **constraint_or_hop_omission** (Bỏ sót điều kiện / thiếu bước suy luận (0 < evidence_recall < 1))
- **Câu hỏi**: what is the english name of Émile Verdets editorial?
- **Độ phủ truy hồi**: `evidence_recall=0.50`, `mrr=1.00` | **Loại mục ngữ cảnh**: `{'chunk': 10, 'relation': 10, 'entity': 7}`
- **Gold docs**: `['Émile Verdet', 'Annales de chimie et de physique']` | **Context docs** (`18`): `['Émile Verdet', 'Index of Middle English Verse', 'Élan vital', 'Bicycling (magazine)', 'National Review', 'Quand nos Aïeux brisèrent leurs entraves', 'International Thomas Merton Society', 'François-Eudes Chanfrault', 'The Human Life Review', 'The Tufts Observer']`

#### 3. `5a75eca555429976ec32bca8` (`bridge`) — **constraint_or_hop_omission** (Bỏ sót điều kiện / thiếu bước suy luận (0 < evidence_recall < 1))
- **Câu hỏi**: Which one of the Long Island Herald newspaper chain serves a village in Nassau County, New York with a population of 6,483?
- **Độ phủ truy hồi**: `evidence_recall=0.50`, `mrr=1.00` | **Loại mục ngữ cảnh**: `{'chunk': 10, 'relation': 10, 'entity': 7}`
- **Gold docs**: `['Nassau Herald', 'Lawrence, Nassau County, New York']` | **Context docs** (`9`): `['Nassau Herald', 'Anton Media Group', 'Miracle Mile (Manhasset)', 'Old Country Road', 'Long Island Electric Railway', 'New York State Route 108', 'Grand Central Parkway', 'The Hudson Reporter', 'Outer barrier']`

#### 4. `5a85ae455542997175ce1ff0` (`bridge`) — **constraint_or_hop_omission** (Bỏ sót điều kiện / thiếu bước suy luận (0 < evidence_recall < 1))
- **Câu hỏi**: What is Rachelle Amy Beinart's role in the film that follows a group of rebels on a mission?
- **Độ phủ truy hồi**: `evidence_recall=0.50`, `mrr=1.00` | **Loại mục ngữ cảnh**: `{'chunk': 10, 'relation': 10, 'entity': 10}`
- **Gold docs**: `['Rachelle Beinart', 'Rogue One']` | **Context docs** (`20`): `['Rachelle Beinart', 'Mercury Rising', 'Silver Circle (film)', 'Unbreakable (film)', 'Exils', 'Rachelle Henry', 'Frenemies (film)', 'Killing Reagan (film)', 'In Country', 'Lay the Favorite']`

#### 5. `5ae39e9c5542990afbd1e195` (`bridge`) — **constraint_or_hop_omission** (Bỏ sót điều kiện / thiếu bước suy luận (0 < evidence_recall < 1))
- **Câu hỏi**: Wangaratta Wahine, an album featuring the work of an Australian Living Treasure, was recorded by what band?
- **Độ phủ truy hồi**: `evidence_recall=0.50`, `mrr=1.00` | **Loại mục ngữ cảnh**: `{'chunk': 10, 'relation': 10, 'entity': 4}`
- **Gold docs**: `['Wangaratta Wahine', 'Michael Leunig']` | **Context docs** (`28`): `['Wangaratta Wahine', 'Australia (Gyroscope song)', 'The Leftovers (Australian band)', 'The Walt', 'Makoto Koshinaka', 'Sick Puppies', 'Mavis Taylor', 'John Hatton (politician)', 'Exterminate! (song)', 'The Nation Blue']`

#### 6. `5a8b128455429971feec463b` (`bridge`) — **constraint_or_hop_omission** (Bỏ sót điều kiện / thiếu bước suy luận (0 < evidence_recall < 1))
- **Câu hỏi**: What city is the women's Vans Triple Crown of Surfing event hosted at?
- **Độ phủ truy hồi**: `evidence_recall=0.50`, `mrr=1.00` | **Loại mục ngữ cảnh**: `{'chunk': 10, 'relation': 6}`
- **Gold docs**: `['Triple Crown of Surfing', 'Haleiwa, Hawaii']` | **Context docs** (`10`): `['Triple Crown of Surfing', 'Reef Hawaiian Pro', 'Andy Irons', 'Triple Crown College Baseball League', 'Dana Brown', 'Andy Finch', 'Triple Crown Trophy', 'Camden Yards Sports Complex', 'Offshore Festival', 'Fort Collins–Loveland Municipal Airport']`

#### 7. `5a738fb4554299623ed4abf9` (`comparison`) — **constraint_or_hop_omission** (Bỏ sót điều kiện / thiếu bước suy luận (0 < evidence_recall < 1))
- **Câu hỏi**: Which of these is further south in China, the Pulandian District or Kaiyuan, Liaoning?
- **Độ phủ truy hồi**: `evidence_recall=0.50`, `mrr=1.00` | **Loại mục ngữ cảnh**: `{'chunk': 10, 'relation': 10, 'entity': 2}`
- **Gold docs**: `['Pulandian District', 'Kaiyuan, Liaoning']` | **Context docs** (`50`): `['Pulandian District', 'Taiyang Subdistrict', 'Kaiyuan West Railway Station', 'Liujiang District', 'Wenling', 'Fuzhoucheng', 'Muling', 'Lingwai Daida', 'Du Zheheng', 'Single Princesses and Blind Dates']`

#### 8. `5a78d38455429970f5fffd94` (`bridge`) — **constraint_or_hop_omission** (Bỏ sót điều kiện / thiếu bước suy luận (0 < evidence_recall < 1))
- **Câu hỏi**: Who is one other client that is represented by the same person that also represents a barrister at Doughty Street Chambers?
- **Độ phủ truy hồi**: `evidence_recall=0.50`, `mrr=0.25` | **Loại mục ngữ cảnh**: `{'chunk': 10, 'relation': 10, 'entity': 1}`
- **Gold docs**: `['Justin Smith (milliner)', 'Amal Clooney']` | **Context docs** (`14`): `['Doughty Street Chambers', 'Doughty Street', 'Edward Fitzgerald (barrister)', 'Amal Clooney', 'Doreen Ketchens', 'Shahram Taghavi', '18 Doughty Street', 'Pupil master', 'Mónica Feria Tinta', 'Guglielmo Verdirame']`

#### 9. `5a84b5975542991dd0999da3` (`bridge`) — **constraint_or_hop_omission** (Bỏ sót điều kiện / thiếu bước suy luận (0 < evidence_recall < 1))
- **Câu hỏi**: In what ecclesiastical province is Stephen Conway currently part of?
- **Độ phủ truy hồi**: `evidence_recall=0.50`, `mrr=1.00` | **Loại mục ngữ cảnh**: `{'chunk': 10, 'relation': 10}`
- **Gold docs**: `['Bishop of Ely', 'Diocese of Salisbury']` | **Context docs** (`15`): `['Bishop of Ely', 'Roman Catholic Ecclesiastical Province of Miami', 'Ecclesiastical Province of Ontario', 'Ecclesiastical province', 'Ecclesiastical Province of Freiburg', 'National Advancement Party of Canada', 'Roman Catholic Archdiocese of Bamenda', 'Roman Catholic Diocese of Kottapuram', "I'm in Love with a Church Girl", 'Richie Furay']`

#### 10. `5ac3090d5542990b17b154fc` (`bridge`) — **wrong_distractor** (Truy hồi nhầm tài liệu nhiễu (không có tài liệu vàng))
- **Câu hỏi**: Operalia, The World Opera Competition helped launch the career of an operatic soprano of what nationality?
- **Độ phủ truy hồi**: `evidence_recall=0.00`, `mrr=0.05` | **Loại mục ngữ cảnh**: `{'chunk': 10, 'relation': 10}`
- **Gold docs**: `['Operalia, The World Opera Competition', 'Sonya Yoncheva']` | **Context docs** (`16`): `['Smiley (alligator)', 'Andrea Carroll (soprano)', 'Écarté', 'Liao Changyong', 'John Bowman (pioneer)', 'Guanqun Yu', 'Dave Bailey (athlete)', 'Maria Katzarava', 'Contraband (2012 film)', "St. John's Regional Medical Center (California)"]`

### Phương pháp: `lightrag_naive` (48/300 câu thiếu bằng chứng, `evidence_all < 1`)

#### 1. `5a8e3ed7554299068b959e82` (`bridge`) — **constraint_or_hop_omission** (Bỏ sót điều kiện / thiếu bước suy luận (0 < evidence_recall < 1))
- **Câu hỏi**: Which band did this American businessman, music publisher, writers' representative, filmmaker and record label executive manage while simultaneously managing this group of the album "More Hot Rocks?"
- **Độ phủ truy hồi**: `evidence_recall=0.50`, `mrr=0.50` | **Loại mục ngữ cảnh**: `{'chunk': 10}`
- **Gold docs**: `['More Hot Rocks (Big Hits &amp; Fazed Cookies)', 'Allen Klein']` | **Context docs** (`9`): `['Hot Rocks 1964–1971', 'Allen Klein', 'Howie Klein', 'Nate Butler', 'Tom Rothrock', 'Hot Snakes', 'Mike Mattison', 'Jonathan Wolfson', 'Let Rock Rule Tour']`

#### 2. `5a7133565542994082a3e65c` (`bridge`) — **wrong_distractor** (Truy hồi nhầm tài liệu nhiễu (không có tài liệu vàng))
- **Câu hỏi**: What Kentucky county has a population of 60,316 and features the Lake Louisvilla neighborhood?
- **Độ phủ truy hồi**: `evidence_recall=0.00`, `mrr=0.00` | **Loại mục ngữ cảnh**: `{'chunk': 10}`
- **Gold docs**: `['Lake Louisvilla, Louisville', 'Oldham County, Kentucky']` | **Context docs** (`2`): `['Westervelt massacre', 'KFC']`

#### 3. `5ac09d265542992a796ded39` (`bridge`) — **constraint_or_hop_omission** (Bỏ sót điều kiện / thiếu bước suy luận (0 < evidence_recall < 1))
- **Câu hỏi**: Erving Goffman was cited as higher than a literary critic on which guide?
- **Độ phủ truy hồi**: `evidence_recall=0.50`, `mrr=1.00` | **Loại mục ngữ cảnh**: `{'chunk': 10}`
- **Gold docs**: `['Erving Goffman', 'Michel Foucault']` | **Context docs** (`10`): `['Erving Goffman', 'The Presentation of Self in Everyday Life', 'Goffman (disambiguation)', 'Dramaturgy (sociology)', 'Impression management', 'George Mills (novel)', 'Philip K. Dick Award', 'Eric J. Wittenberg', 'Stanislav Kostka Neumann', 'Esquire (magazine)']`

#### 4. `5a75eca555429976ec32bca8` (`bridge`) — **constraint_or_hop_omission** (Bỏ sót điều kiện / thiếu bước suy luận (0 < evidence_recall < 1))
- **Câu hỏi**: Which one of the Long Island Herald newspaper chain serves a village in Nassau County, New York with a population of 6,483?
- **Độ phủ truy hồi**: `evidence_recall=0.50`, `mrr=1.00` | **Loại mục ngữ cảnh**: `{'chunk': 10}`
- **Gold docs**: `['Nassau Herald', 'Lawrence, Nassau County, New York']` | **Context docs** (`7`): `['Nassau Herald', 'Anton Media Group', 'Miracle Mile (Manhasset)', 'Old Country Road', 'Long Island Electric Railway', 'New York State Route 108', 'Grand Central Parkway']`

#### 5. `5a78d38455429970f5fffd94` (`bridge`) — **constraint_or_hop_omission** (Bỏ sót điều kiện / thiếu bước suy luận (0 < evidence_recall < 1))
- **Câu hỏi**: Who is one other client that is represented by the same person that also represents a barrister at Doughty Street Chambers?
- **Độ phủ truy hồi**: `evidence_recall=0.50`, `mrr=0.25` | **Loại mục ngữ cảnh**: `{'chunk': 10}`
- **Gold docs**: `['Justin Smith (milliner)', 'Amal Clooney']` | **Context docs** (`10`): `['Doughty Street Chambers', 'Doughty Street', 'Edward Fitzgerald (barrister)', 'Amal Clooney', 'Doreen Ketchens', 'Shahram Taghavi', 'Judith Richards Hope', '18 Doughty Street', 'Dappy', 'Abraham M. Radcliffe']`

#### 6. `5ac325495542995ef918c12e` (`bridge`) — **constraint_or_hop_omission** (Bỏ sót điều kiện / thiếu bước suy luận (0 < evidence_recall < 1))
- **Câu hỏi**: Which region of Ghana was the city where Akrofuom is located? 
- **Độ phủ truy hồi**: `evidence_recall=0.50`, `mrr=1.00` | **Loại mục ngữ cảnh**: `{'chunk': 10}`
- **Gold docs**: `['Akrofuom (Ghana parliament constituency)', 'Obuasi Municipal District']` | **Context docs** (`9`): `['Akrofuom (Ghana parliament constituency)', 'Western Region (Ghana)', 'Tafo', 'Ashanti Region', 'Tema', 'Techimantia', 'Dodi Papase', 'Albania', 'Prempeh College']`

#### 7. `5ae39e9c5542990afbd1e195` (`bridge`) — **constraint_or_hop_omission** (Bỏ sót điều kiện / thiếu bước suy luận (0 < evidence_recall < 1))
- **Câu hỏi**: Wangaratta Wahine, an album featuring the work of an Australian Living Treasure, was recorded by what band?
- **Độ phủ truy hồi**: `evidence_recall=0.50`, `mrr=1.00` | **Loại mục ngữ cảnh**: `{'chunk': 10}`
- **Gold docs**: `['Wangaratta Wahine', 'Michael Leunig']` | **Context docs** (`10`): `['Wangaratta Wahine', 'Australia (Gyroscope song)', 'The Leftovers (Australian band)', 'The Preytells', 'Bloc Party', 'The Walt', 'Makoto Koshinaka', 'Bloodstained Endurance', 'Anuthatantrum', 'The Fire Theft']`

#### 8. `5a7f244255429934daa2fcec` (`bridge`) — **constraint_or_hop_omission** (Bỏ sót điều kiện / thiếu bước suy luận (0 < evidence_recall < 1))
- **Câu hỏi**: St. John's College, Belize offers an education in a tradition in which what three subjects were the core?
- **Độ phủ truy hồi**: `evidence_recall=0.50`, `mrr=1.00` | **Loại mục ngữ cảnh**: `{'chunk': 10}`
- **Gold docs**: `["St. John's College, Belize", 'Liberal arts education']` | **Context docs** (`8`): `['Liberal arts education', "St. John's High School (South Carolina)", "List of St. John's Seminary (California) people", 'Aalborghus Gymnasium', 'Triple Crown College Baseball League', 'History of Tufts University', 'National Review Board', "St. Joseph's Intermediate and Commercial School"]`

#### 9. `5ac2659b55429963665199a1` (`bridge`) — **constraint_or_hop_omission** (Bỏ sót điều kiện / thiếu bước suy luận (0 < evidence_recall < 1))
- **Câu hỏi**: How many laps did Harry Prowell run during the 10,000 metres race at the 1967 Pan American Games?
- **Độ phủ truy hồi**: `evidence_recall=0.50`, `mrr=1.00` | **Loại mục ngữ cảnh**: `{'chunk': 10}`
- **Gold docs**: `['Harry Prowell', '10,000 metres']` | **Context docs** (`8`): `['Harry Prowell', 'Paul Hornung', 'Dave Bailey (athlete)', 'Marius Urzică', 'Brian MacLaren', 'Andy Irons', 'Sinimole Paulose', '1500 metres']`

#### 10. `5a8e42d15542995a26add4a6` (`comparison`) — **constraint_or_hop_omission** (Bỏ sót điều kiện / thiếu bước suy luận (0 < evidence_recall < 1))
- **Câu hỏi**: Zhangye and Nan'an, Fujian are both located where?
- **Độ phủ truy hồi**: `evidence_recall=0.50`, `mrr=1.00` | **Loại mục ngữ cảnh**: `{'chunk': 10}`
- **Gold docs**: `['Zhangye', "Nan'an, Fujian"]` | **Context docs** (`8`): `['Zhangye', 'Zhangye National Geopark', 'Zhangye Railway Station', 'Changle District', 'Zhangye West Railway Station', 'Zhangye Ganzhou Airport', 'Fuzhoucheng', 'Fujian Medical University']`

### Phương pháp: `lightrag_local` (66/300 câu thiếu bằng chứng, `evidence_all < 1`)

#### 1. `5a85ae455542997175ce1ff0` (`bridge`) — **constraint_or_hop_omission** (Bỏ sót điều kiện / thiếu bước suy luận (0 < evidence_recall < 1))
- **Câu hỏi**: What is Rachelle Amy Beinart's role in the film that follows a group of rebels on a mission?
- **Độ phủ truy hồi**: `evidence_recall=0.50`, `mrr=1.00` | **Loại mục ngữ cảnh**: `{'chunk': 10, 'relation': 8}`
- **Gold docs**: `['Rachelle Beinart', 'Rogue One']` | **Context docs** (`9`): `['Rachelle Beinart', 'Rachelle Henry', "Amy O'Neill", 'Rachelle Lefevre', "Bab's Matinee Idol", 'James Garner filmography', 'Blitz Kids', 'Mark Lee Ping-bing', "Bab's Diary"]`

#### 2. `5ae346365542991a06ce9985` (`bridge`) — **constraint_or_hop_omission** (Bỏ sót điều kiện / thiếu bước suy luận (0 < evidence_recall < 1))
- **Câu hỏi**: The vynil collectible Vinylmation are all shaped with the body of a cartoon character created by who ?
- **Độ phủ truy hồi**: `evidence_recall=0.50`, `mrr=1.00` | **Loại mục ngữ cảnh**: `{'chunk': 10, 'relation': 8}`
- **Gold docs**: `['Vinylmation', 'Mickey Mouse']` | **Context docs** (`14`): `['Vinylmation', 'The Very Best of Billy Idol: Idolize Yourself', 'Billy Idol', 'Francis Tresham (game designer)', 'Cyberpunk (album)', 'Ross Winans', 'Giovanola', 'Ang Utol Kong Hoodlum', 'Idol Songs: 11 of the Best', "Devil's Playground (album)"]`

#### 3. `5ab7de455542992aa3b8c864` (`bridge`) — **constraint_or_hop_omission** (Bỏ sót điều kiện / thiếu bước suy luận (0 < evidence_recall < 1))
- **Câu hỏi**: Janet Williams has performed with an internationally recognized solo pianist whose recordings have earned him five what?
- **Độ phủ truy hồi**: `evidence_recall=0.50`, `mrr=1.00` | **Loại mục ngữ cảnh**: `{'chunk': 1, 'relation': 10, 'entity': 10}`
- **Gold docs**: `['Janet Williams (soprano)', 'Vladimir Ashkenazy']` | **Context docs** (`1`): `['Janet Williams (soprano)']`

#### 4. `5ae54c085542992663a4f1c4` (`bridge`) — **constraint_or_hop_omission** (Bỏ sót điều kiện / thiếu bước suy luận (0 < evidence_recall < 1))
- **Câu hỏi**: What are some other areas that share a common deer species with the forests of Mara and Mondrem?
- **Độ phủ truy hồi**: `evidence_recall=0.50`, `mrr=1.00` | **Loại mục ngữ cảnh**: `{'chunk': 10, 'relation': 7}`
- **Gold docs**: `['Forests of Mara and Mondrem', 'Fallow deer']` | **Context docs** (`13`): `['Forests of Mara and Mondrem', 'Visayan spotted deer', '.240 Apex', 'Fen', 'Mario Martinez (painter)', 'Moe Szyslak', '1965 Carmel mid-air collision', 'Ambattur', 'Binomial pair', 'Ernest Piggott']`

#### 5. `5add016e5542992c1e3a250b` (`bridge`) — **constraint_or_hop_omission** (Bỏ sót điều kiện / thiếu bước suy luận (0 < evidence_recall < 1))
- **Câu hỏi**: What made the man who abolished the Consell in 1718 resume the throne?
- **Độ phủ truy hồi**: `evidence_recall=0.50`, `mrr=1.00` | **Loại mục ngữ cảnh**: `{'chunk': 10, 'relation': 6}`
- **Gold docs**: `['Gran i General Consell', 'Philip V of Spain']` | **Context docs** (`12`): `['Gran i General Consell', 'Earl Cowper', 'Compromise of 1790', 'History of the New Jersey State Constitution', 'Francis Tresham (game designer)', 'Irish measure', 'Quadrille (card game)', 'The Picture of Dorian Gray (1917 film)', "A Woman's Triumph", 'No. 1 Squadron RAAF']`

#### 6. `5a8466a75542993344746108` (`bridge`) — **constraint_or_hop_omission** (Bỏ sót điều kiện / thiếu bước suy luận (0 < evidence_recall < 1))
- **Câu hỏi**: What is the name of the so-called reform opera for Vienna that came before the one first performed in Vienna in the presence of Empress Maria Theresa?
- **Độ phủ truy hồi**: `evidence_recall=0.50`, `mrr=1.00` | **Loại mục ngữ cảnh**: `{'chunk': 10, 'relation': 6}`
- **Gold docs**: `['Paride ed Elena', 'Orfeo ed Euridice']` | **Context docs** (`13`): `['Orfeo ed Euridice', 'Romolo ed Ersilia (Hasse)', 'Maria Theresa (film)', 'Gottlieb Muffat', 'Maria Theresa (disambiguation)', 'Maria Theresa thaler', 'Maria Theresa of Austria (1801–1855)', 'Alfred von Arneth', 'Adam František Kollár', 'Blitz Kids']`

#### 7. `5ac2659b55429963665199a1` (`bridge`) — **constraint_or_hop_omission** (Bỏ sót điều kiện / thiếu bước suy luận (0 < evidence_recall < 1))
- **Câu hỏi**: How many laps did Harry Prowell run during the 10,000 metres race at the 1967 Pan American Games?
- **Độ phủ truy hồi**: `evidence_recall=0.50`, `mrr=1.00` | **Loại mục ngữ cảnh**: `{'chunk': 10, 'relation': 7}`
- **Gold docs**: `['Harry Prowell', '10,000 metres']` | **Context docs** (`10`): `['Harry Prowell', 'Dave Bailey (athlete)', 'Brian MacLaren', '1500 metres', 'Ross MacKenzie (athlete)', 'Ten Guitars', 'Kavita Tungar', 'John Lindsay (Paralympian)', 'Sanna Abubkheet', 'Rossana de los Ríos']`

#### 8. `5ae234385542992decbdcc59` (`bridge`) — **constraint_or_hop_omission** (Bỏ sót điều kiện / thiếu bước suy luận (0 < evidence_recall < 1))
- **Câu hỏi**: in 1992 Spengler Cup all matches were played at the home arena of what professional Swiss ice hockey club 
- **Độ phủ truy hồi**: `evidence_recall=0.50`, `mrr=1.00` | **Loại mục ngữ cảnh**: `{'chunk': 10, 'relation': 1}`
- **Gold docs**: `['1992 Spengler Cup', 'HC Davos']` | **Context docs** (`10`): `['1992 Spengler Cup', '1992 Stanley Cup Finals', 'Exterminate! (song)', 'Rossana de los Ríos', 'Zachary Throne', 'John Lindsay (Paralympian)', 'List of songs recorded by Myles Kennedy', 'Paul Schrader', 'Deewana (1992 film)', 'Theresa Randle']`

#### 9. `5a7b5af7554299042af8f752` (`bridge`) — **constraint_or_hop_omission** (Bỏ sót điều kiện / thiếu bước suy luận (0 < evidence_recall < 1))
- **Câu hỏi**: The company that created the Data Universal Numbering System has a database that contains how many business records?
- **Độ phủ truy hồi**: `evidence_recall=0.50`, `mrr=1.00` | **Loại mục ngữ cảnh**: `{'chunk': 10, 'relation': 10, 'entity': 6}`
- **Gold docs**: `['Data Universal Numbering System', 'Dun &amp; Bradstreet']` | **Context docs** (`11`): `['Data Universal Numbering System', 'Universal Numbering System', 'ATA 100', 'Calypso Ichthyological Database', 'Dental notation', 'Broward County Uniform Station Numbering', 'Dynkin system', 'Eugene Dynkin', 'List of compositions by Béla Bartók', 'Bukovyna Airlines']`

#### 10. `5abbcfaf5542993f40c73ba9` (`bridge`) — **constraint_or_hop_omission** (Bỏ sót điều kiện / thiếu bước suy luận (0 < evidence_recall < 1))
- **Câu hỏi**: Nicole Gordon won a silver medal with Sara Petersen int he women's doubles at a competition held in what city?
- **Độ phủ truy hồi**: `evidence_recall=0.50`, `mrr=1.00` | **Loại mục ngữ cảnh**: `{'chunk': 10, 'relation': 10}`
- **Gold docs**: `['Nicole Gordon (badminton)', '2002 Commonwealth Games']` | **Context docs** (`13`): `['Nicole Gordon (badminton)', 'Rachel Willis-Sørensen', 'Reza Parsa', 'Marjorie Scardino', '+44 (band)', 'Kim Johnston Ulrich', 'Nick Carter (musician)', 'Nigel Coan', 'Electric Guitars', 'Josann McGibbon']`

### Phương pháp: `lightrag_global` (195/300 câu thiếu bằng chứng, `evidence_all < 1`)

#### 1. `5a738fb4554299623ed4abf9` (`comparison`) — **constraint_or_hop_omission** (Bỏ sót điều kiện / thiếu bước suy luận (0 < evidence_recall < 1))
- **Câu hỏi**: Which of these is further south in China, the Pulandian District or Kaiyuan, Liaoning?
- **Độ phủ truy hồi**: `evidence_recall=0.50`, `mrr=1.00` | **Loại mục ngữ cảnh**: `{'chunk': 10, 'relation': 10, 'entity': 1}`
- **Gold docs**: `['Pulandian District', 'Kaiyuan, Liaoning']` | **Context docs** (`50`): `['Pulandian District', 'King Kang of Chu', 'Stele of Sulaiman', 'Taiyang Subdistrict', 'India', 'List of companies of India', 'Mingli Sar', 'Lingwai Daida', 'Single Princesses and Blind Dates', 'Muling']`

#### 2. `5a8af1e255429950cd6afc28` (`bridge`) — **constraint_or_hop_omission** (Bỏ sót điều kiện / thiếu bước suy luận (0 < evidence_recall < 1))
- **Câu hỏi**: Who is the English Professional Footballer that is the niece of a former footballer born in the same place as where he plays? 
- **Độ phủ truy hồi**: `evidence_recall=0.50`, `mrr=0.50` | **Loại mục ngữ cảnh**: `{'chunk': 10, 'relation': 9}`
- **Gold docs**: `['John Alexander (footballer, born 1955)', 'Trent Alexander-Arnold']` | **Context docs** (`15`): `['Nick Powell', 'Trent Alexander-Arnold', 'EFL Cup', 'Ernest Piggott', 'Namath: From Beaver Falls to Broadway', 'South Liverpool F.C.', '2017–18 Wigan Athletic F.C. season', 'Lichfield Cathedral', 'J. M. Barrie', '2013–14 Midlands football leagues (levels 9–10)']`

#### 3. `5a7f22005542993067513656` (`comparison`) — **constraint_or_hop_omission** (Bỏ sót điều kiện / thiếu bước suy luận (0 < evidence_recall < 1))
- **Câu hỏi**:  Among Kele Okereke and Jon Hume who made the New Zealand band Evermore?
- **Độ phủ truy hồi**: `evidence_recall=0.50`, `mrr=1.00` | **Loại mục ngữ cảnh**: `{'chunk': 10, 'relation': 10, 'entity': 1}`
- **Gold docs**: `['Kele Okereke', 'Jon Hume']` | **Context docs** (`14`): `['Jon Hume', 'Dann Hume', 'Light Surrounding You', 'Evermore (Evermore album)', 'Running (Evermore song)', 'John Reis', 'Between the Lines (Evermore song)', 'Ten Guitars', 'See You in Magic', 'Heavenly Creatures']`

#### 4. `5adcd4325542994d58a2f6ed` (`comparison`) — **constraint_or_hop_omission** (Bỏ sót điều kiện / thiếu bước suy luận (0 < evidence_recall < 1))
- **Câu hỏi**: Are Colocasia and Coronilla both flowering plants?
- **Độ phủ truy hồi**: `evidence_recall=0.50`, `mrr=1.00` | **Loại mục ngữ cảnh**: `{'chunk': 10, 'relation': 8}`
- **Gold docs**: `['Colocasia', 'Coronilla']` | **Context docs** (`12`): `['Colocasia', 'Gaillardia', 'Hydrangea', 'Caryophyllales', 'Wolffia arrhiza', 'Xanthosoma', 'Caladium', 'Crepis', 'Eryngium', 'Chrysanthemum japonense']`

#### 5. `5a8a1aea5542992e4fca8508` (`comparison`) — **constraint_or_hop_omission** (Bỏ sót điều kiện / thiếu bước suy luận (0 < evidence_recall < 1))
- **Câu hỏi**: Are Myles Kennedy and SafetySuit both associated with rock bands?
- **Độ phủ truy hồi**: `evidence_recall=0.50`, `mrr=0.50` | **Loại mục ngữ cảnh**: `{'chunk': 10, 'relation': 2}`
- **Gold docs**: `['Myles Kennedy', 'SafetySuit']` | **Context docs** (`12`): `['List of songs recorded by Myles Kennedy', 'Myles Kennedy', 'Cosmic Dust (band)', 'Myles Kennedy discography', 'John Reis', 'Bent to Fly', 'Jimmy Chamberlin', 'Creed (band)', 'Mike Byrne (musician)', 'World on Fire World Tour']`

#### 6. `5a861ea85542994775f60700` (`comparison`) — **constraint_or_hop_omission** (Bỏ sót điều kiện / thiếu bước suy luận (0 < evidence_recall < 1))
- **Câu hỏi**: Were Robert Holdstock and H. L. Mencken both known for being satirists?
- **Độ phủ truy hồi**: `evidence_recall=0.50`, `mrr=1.00` | **Loại mục ngữ cảnh**: `{'chunk': 10, 'relation': 10, 'entity': 2}`
- **Gold docs**: `['Robert Holdstock', 'H. L. Mencken']` | **Context docs** (`20`): `['H. L. Mencken', 'The American Mercury', 'Stanley Elkin', 'Stanley Bing', 'Michel Foucault', "Commedia dell'arte", 'Eugène Ionesco', 'Pierrot lunaire (book)', 'Joey Bishop', 'Donald Allen']`

#### 7. `5a80ae105542992bc0c4a7a2` (`comparison`) — **wrong_distractor** (Truy hồi nhầm tài liệu nhiễu (không có tài liệu vàng))
- **Câu hỏi**: What occupation is shared by both Marge Piercy and Richard Aldington?
- **Độ phủ truy hồi**: `evidence_recall=0.00`, `mrr=0.00` | **Loại mục ngữ cảnh**: `{'chunk': 10, 'relation': 7}`
- **Gold docs**: `['Marge Piercy', 'Richard Aldington']` | **Context docs** (`14`): `['The Padlock', 'Gin', 'Maurice Browne', 'Wanding Border Economic Cooperation Zone', 'Conjoined Fetus Lady', 'Joint Special Operations Command (Jordan)', 'Polyrically Uncorrect', 'Giovanola', 'Chickenlover', 'United States v. Olano']`

#### 8. `5a8f64e0554299458435d60b` (`comparison`) — **wrong_distractor** (Truy hồi nhầm tài liệu nhiễu (không có tài liệu vàng))
- **Câu hỏi**: Which documentary film was released first, Chicken Ranch or The End of Suburbia?
- **Độ phủ truy hồi**: `evidence_recall=0.00`, `mrr=0.00` | **Loại mục ngữ cảnh**: `{'chunk': 10, 'relation': 4}`
- **Gold docs**: `['Chicken Ranch (film)', 'The End of Suburbia']` | **Context docs** (`12`): `['Last Day of Freedom', 'Dee Hibbert-Jones', 'The Coconut Revolution', 'Danny Boyle', "Sister Rose's Passion", 'Christopher McLeod', 'Unglassed Windows Cast a Terrible Reflection', 'Peter Richardson (filmmaker)', 'The Devil Came on Horseback', 'Dominica: Charting a Future for Paradise']`

#### 9. `5ac3090d5542990b17b154fc` (`bridge`) — **constraint_or_hop_omission** (Bỏ sót điều kiện / thiếu bước suy luận (0 < evidence_recall < 1))
- **Câu hỏi**: Operalia, The World Opera Competition helped launch the career of an operatic soprano of what nationality?
- **Độ phủ truy hồi**: `evidence_recall=0.50`, `mrr=0.11` | **Loại mục ngữ cảnh**: `{'chunk': 10, 'relation': 10, 'entity': 6}`
- **Gold docs**: `['Operalia, The World Opera Competition', 'Sonya Yoncheva']` | **Context docs** (`9`): `['Andrea Carroll (soprano)', 'Liao Changyong', 'Guanqun Yu', 'Maria Katzarava', 'Rachel Willis-Sørensen', 'Ao Li', 'Bogdan Volkov', 'Joseph Calleja', 'Sonya Yoncheva']`

#### 10. `5a79bed05542994bb9457053` (`comparison`) — **wrong_distractor** (Truy hồi nhầm tài liệu nhiễu (không có tài liệu vàng))
- **Câu hỏi**: Who is younger, Dan Bejar and Makoto Koshinaka?
- **Độ phủ truy hồi**: `evidence_recall=0.00`, `mrr=0.00` | **Loại mục ngữ cảnh**: `{'chunk': 10, 'relation': 10, 'entity': 1}`
- **Gold docs**: `['Dan Bejar', 'Makoto Koshinaka']` | **Context docs** (`20`): `['Karaoke Star Jr.', 'The Notebook', 'The New Maverick', 'Lennon or McCartney', 'Shady Deal at Sunny Acres', 'The Hour of Bewilderbeast', 'Badly Drawn Boy', 'About a Boy (film)', 'James Garner filmography', 'Tom Rothrock']`
