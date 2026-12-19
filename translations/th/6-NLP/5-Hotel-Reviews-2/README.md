# การวิเคราะห์ความรู้สึกจากรีวิวโรงแรม

ตอนนี้คุณได้สำรวจชุดข้อมูลอย่างละเอียดแล้ว ก็ถึงเวลาคัดกรองคอลัมน์ จากนั้นใช้เทคนิค NLP กับชุดข้อมูลเพื่อค้นพบข้อมูลเชิงลึกใหม่ ๆ เกี่ยวกับโรงแรม

## [แบบทดสอบก่อนเรียน](https://ff-quizzes.netlify.app/en/ml/quiz/39)

### การคัดกรองและการวิเคราะห์ความรู้สึก

อย่างที่คุณคงสังเกตเห็น ชุดข้อมูลมีปัญหาอยู่บ้าง บางคอลัมน์เต็มไปด้วยข้อมูลที่ไม่มีประโยชน์ ส่วนคอลัมน์อื่น ๆ ดูเหมือนจะไม่ถูกต้อง หากข้อมูลเหล่านั้นถูกต้อง ก็ยังไม่ชัดเจนว่าคำนวณมาอย่างไร และไม่สามารถตรวจสอบคำตอบได้อย่างอิสระด้วยการคำนวณของคุณเอง

## แบบฝึกหัด: ประมวลผลข้อมูลเพิ่มเติมอีกเล็กน้อย

ทำความสะอาดข้อมูลเพิ่มเติมอีกเล็กน้อย เพิ่มคอลัมน์ที่จะเป็นประโยชน์ในภายหลัง เปลี่ยนค่าในคอลัมน์อื่น ๆ และลบบางคอลัมน์ออกทั้งหมด

1. การประมวลผลคอลัมน์เบื้องต้น

   1. ลบ `lat` และ `lng`

   2. แทนที่ค่าใน `Hotel_Address` ด้วยค่าต่อไปนี้ (หากที่อยู่มีชื่อเมืองและประเทศซ้ำกัน ให้เปลี่ยนเป็นเพียงชื่อเมืองและประเทศ).

      เมืองและประเทศเดียวที่มีอยู่ในชุดข้อมูลนี้คือ:

      อัมสเตอร์ดัม ประเทศเนเธอร์แลนด์

      บาร์เซโลนา ประเทศสเปน

      ลอนดอน สหราชอาณาจักร

      มิลาน ประเทศอิตาลี

      ปารีส ประเทศฝรั่งเศส

      เวียนนา ประเทศออสเตรีย 

      ```python
      def replace_address(row):
          if "Netherlands" in row["Hotel_Address"]:
              return "Amsterdam, Netherlands"
          elif "Barcelona" in row["Hotel_Address"]:
              return "Barcelona, Spain"
          elif "United Kingdom" in row["Hotel_Address"]:
              return "London, United Kingdom"
          elif "Milan" in row["Hotel_Address"]:        
              return "Milan, Italy"
          elif "France" in row["Hotel_Address"]:
              return "Paris, France"
          elif "Vienna" in row["Hotel_Address"]:
              return "Vienna, Austria" 
      
      # Replace all the addresses with a shortened, more useful form
      df["Hotel_Address"] = df.apply(replace_address, axis = 1)
      # The sum of the value_counts() should add up to the total number of reviews
      print(df["Hotel_Address"].value_counts())
      ```

      ตอนนี้คุณสามารถสืบค้นข้อมูลระดับประเทศได้แล้ว:

      ```python
      display(df.groupby("Hotel_Address").agg({"Hotel_Name": "nunique"}))
      ```

      | Hotel_Address          | Hotel_Name |
      | :--------------------- | :--------: |
      | อัมสเตอร์ดัม ประเทศเนเธอร์แลนด์ |    105     |
      | บาร์เซโลนา ประเทศสเปน       |    211     |
      | ลอนดอน สหราชอาณาจักร |    400     |
      | มิลาน ประเทศอิตาลี           |    162     |
      | ปารีส ประเทศฝรั่งเศส          |    458     |
      | เวียนนา ประเทศออสเตรีย        |    158     |

2. ประมวลผลคอลัมน์เมตารีวิวของโรงแรม

  1. ลบ `Additional_Number_of_Scoring`

  1. แทนที่ `Total_Number_of_Reviews` ด้วยจำนวนรีวิวทั้งหมดของโรงแรมนั้นที่มีอยู่จริงในชุดข้อมูล 

  1. แทนที่ `Average_Score` ด้วยคะแนนที่เราคำนวณเอง

  ```python
  # Drop `Additional_Number_of_Scoring`
  df = df.drop(["Additional_Number_of_Scoring"], axis = 1)
  # Replace `Total_Number_of_Reviews` and `Average_Score` with our own calculated values
  df.Total_Number_of_Reviews = df.groupby('Hotel_Name').transform('count')
  df.Average_Score = round(df.groupby('Hotel_Name').Reviewer_Score.transform('mean'), 1)
  ```

3. ประมวลผลคอลัมน์รีวิว

   1. ลบ `Review_Total_Negative_Word_Counts`, `Review_Total_Positive_Word_Counts`, `Review_Date` และ `days_since_review`

   2. เก็บ `Reviewer_Score`, `Negative_Review`และ `Positive_Review` ไว้ตามเดิม
     
   3. เก็บ `Tags` ไว้ก่อน

     - We'll be doing some additional filtering operations on the tags in the next section and then tags will be dropped

4. ประมวลผลคอลัมน์ผู้รีวิว

  1. ลบ `Total_Number_of_Reviews_Reviewer_Has_Given`
  
  2. เก็บ `Reviewer_Nationality`

### คอลัมน์แท็ก

คอลัมน์ `Tag` มีปัญหา เพราะเป็นรายการ (ในรูปแบบข้อความ) ที่จัดเก็บไว้ในคอลัมน์นี้ น่าเสียดายที่ลำดับและจำนวนหมวดย่อยในคอลัมน์นี้ไม่เหมือนกันเสมอไป การระบุวลีที่สนใจให้ถูกต้องด้วยตนเองเป็นเรื่องยาก เพราะมีข้อมูล 515,000 แถว โรงแรม 1427 แห่ง และแต่ละแห่งมีตัวเลือกเล็ก ๆ น้อย ๆ ที่แตกต่างกันซึ่งผู้รีวิวเลือกได้ นี่คือจุดที่ NLP โดดเด่น คุณสามารถสแกนข้อความเพื่อหาวลีที่พบบ่อยที่สุดและนับจำนวนได้

น่าเสียดายที่เราไม่ได้สนใจคำเดี่ยว ๆ แต่สนใจวลีที่ประกอบด้วยหลายคำ (เช่น *การเดินทางเพื่อธุรกิจ*)การเรียกใช้อัลกอริทึมแจกแจงความถี่ของวลีหลายคำกับข้อมูลจำนวนมากขนาดนั้น (คำจำนวน 6762646 คำ) อาจใช้เวลานานมาก แต่หากยังไม่ได้ดูข้อมูล ก็ดูเหมือนว่าเป็นค่าใช้จ่ายที่จำเป็น การวิเคราะห์ข้อมูลเชิงสำรวจมีประโยชน์ตรงนี้ เพราะคุณได้เห็นตัวอย่างแท็ก เช่น `[' Business trip  ', ' Solo traveler ', ' Single Room ', ' Stayed 5 nights ', ' Submitted from  a mobile device ']` คุณจึงเริ่มตั้งคำถามได้ว่าจะลดปริมาณการประมวลผลที่ต้องทำลงได้มากหรือไม่ โชคดีที่ทำได้ แต่ก่อนอื่นคุณต้องทำตามขั้นตอนสองสามอย่างเพื่อพิจารณาว่าแท็กใดน่าสนใจ

### การคัดกรองแท็ก

โปรดจำไว้ว่าเป้าหมายของชุดข้อมูลคือการเพิ่มข้อมูลความรู้สึกและคอลัมน์ที่จะช่วยให้คุณเลือกโรงแรมที่ดีที่สุด (สำหรับตัวคุณเอง หรืออาจเป็นงานของลูกค้าที่มอบหมายให้คุณสร้างบอตแนะนำโรงแรม)คุณต้องถามตัวเองว่าแท็กเหล่านี้มีประโยชน์ในชุดข้อมูลสุดท้ายหรือไม่ ต่อไปนี้คือตัวอย่างการตีความแบบหนึ่ง (หากคุณต้องการชุดข้อมูลนี้ด้วยเหตุผลอื่น แท็กที่แตกต่างกันก็อาจยังคงอยู่ในชุดข้อมูล/จากตัวเลือกที่คัดไว้):

1. ประเภทของการเดินทางเกี่ยวข้อง และควรเก็บไว้
2. ประเภทของกลุ่มผู้เข้าพักมีความสำคัญ และควรเก็บไว้
3. ประเภทของห้อง ห้องสวีต หรือสตูดิโอที่ผู้เข้าพักพักไม่เกี่ยวข้อง (โรงแรมทุกแห่งมีห้องพักที่แทบจะเหมือนกัน)
4. อุปกรณ์ที่ใช้ส่งรีวิวไม่เกี่ยวข้อง
5. จำนวนคืนที่ผู้รีวิวเข้าพัก *อาจ* เกี่ยวข้องได้ หากคุณเชื่อมโยงการเข้าพักที่นานกว่ากับความชอบโรงแรมที่มากขึ้น แต่ก็เป็นการคาดเดาเกินไป และน่าจะไม่เกี่ยวข้อง

สรุปคือ **เก็บแท็กไว้ 2 ประเภท และลบประเภทอื่นออก**.

ก่อนอื่น คุณไม่ควรนับแท็กจนกว่าจะจัดให้อยู่ในรูปแบบที่ดีขึ้น ซึ่งหมายถึงการเอาวงเล็บเหลี่ยมและเครื่องหมายคำพูดออก คุณทำได้หลายวิธี แต่ควรเลือกวิธีที่เร็วที่สุด เพราะการประมวลผลข้อมูลจำนวนมากอาจใช้เวลานาน โชคดีที่ pandas มีวิธีง่าย ๆ สำหรับแต่ละขั้นตอนเหล่านี้

```Python
# Remove opening and closing brackets
df.Tags = df.Tags.str.strip("[']")
# remove all quotes too
df.Tags = df.Tags.str.replace(" ', '", ",", regex = False)
```

แท็กแต่ละรายการจะมีลักษณะประมาณนี้: `Business trip, Solo traveler, Single Room, Stayed 5 nights, Submitted from a mobile device`. 

ต่อไปเราพบปัญหา รีวิวหรือแถวข้อมูลบางรายการมี 5 คอลัมน์ บางรายการมี 3 คอลัมน์ และบางรายการมี 6 คอลัมน์ ซึ่งเป็นผลจากวิธีสร้างชุดข้อมูลและแก้ไขได้ยาก คุณต้องการนับความถี่ของแต่ละวลี แต่แต่ละรีวิวมีลำดับไม่เหมือนกัน จึงอาจนับคลาดเคลื่อน และโรงแรมอาจไม่ได้รับแท็กที่ควรได้รับ

แต่คุณจะใช้ประโยชน์จากลำดับที่แตกต่างกัน เพราะแท็กแต่ละรายการมีหลายคำและคั่นด้วยเครื่องหมายจุลภาคด้วย! วิธีที่ง่ายที่สุดคือสร้างคอลัมน์ชั่วคราว 6 คอลัมน์ โดยใส่แท็กแต่ละรายการลงในคอลัมน์ที่ตรงกับลำดับของแท็ก จากนั้นรวมทั้ง 6 คอลัมน์เป็นคอลัมน์เดียวขนาดใหญ่ แล้วเรียกใช้ `value_counts()` กับคอลัมน์ที่ได้ เมื่อนำผลลัพธ์มาแสดง คุณจะเห็นว่ามีแท็กที่ไม่ซ้ำกัน 2428 รายการ ต่อไปนี้คือตัวอย่างบางส่วน:

| แท็ก                            | จำนวน  |
| ------------------------------ | ------ |
| ท่องเที่ยวเพื่อพักผ่อน                   | 417778 |
| ส่งจากอุปกรณ์เคลื่อนที่ | 307640 |
| คู่รัก                         | 252294 |
| พัก 1 คืน                 | 193645 |
| พัก 2 คืน                | 133937 |
| เดินทางคนเดียว                  | 108545 |
| พัก 3 คืน                | 95821  |
| เดินทางเพื่อธุรกิจ                  | 82939  |
| กลุ่ม                          | 65392  |
| ครอบครัวที่มีเด็กเล็ก     | 61015  |
| พัก 4 คืน                | 47817  |
| ห้องเตียงใหญ่                    | 35207  |
| ห้องเตียงใหญ่แบบมาตรฐาน           | 32248  |
| ห้องเตียงใหญ่แบบซูพีเรียร์           | 31393  |
| ครอบครัวที่มีเด็กโต     | 26349  |
| ห้องเตียงใหญ่แบบดีลักซ์             | 24823  |
| ห้องเตียงใหญ่หรือเตียงแฝด            | 22393  |
| พัก 5 คืน                | 20845  |
| ห้องเตียงใหญ่หรือเตียงแฝดแบบมาตรฐาน   | 17483  |
| ห้องเตียงใหญ่แบบคลาสสิก            | 16989  |
| ห้องเตียงใหญ่หรือเตียงแฝดแบบซูพีเรียร์   | 13570  |
| 2 ห้อง                        | 12393  |

แท็กที่พบบ่อยบางรายการ เช่น `Submitted from a mobile device` ไม่มีประโยชน์สำหรับเรา ดังนั้นการลบแท็กเหล่านั้นก่อนนับความถี่ของวลีอาจเป็นความคิดที่ดี แต่การดำเนินการนี้รวดเร็วมากจนคุณจะเก็บไว้แล้วมองข้ามไปก็ได้

### การลบแท็กจำนวนคืนที่เข้าพัก

การลบแท็กเหล่านี้เป็นขั้นตอนที่ 1 ซึ่งช่วยลดจำนวนแท็กทั้งหมดที่ต้องพิจารณาลงเล็กน้อย โปรดทราบว่าคุณไม่ได้ลบแท็กเหล่านี้ออกจากชุดข้อมูล แต่เพียงไม่นำมาพิจารณาเป็นค่าที่จะนับ/เก็บไว้ในชุดข้อมูลรีวิว

| จำนวนคืนที่เข้าพัก   | จำนวน  |
| ---------------- | ------ |
| พัก 1 คืน   | 193645 |
| พัก  2 คืน | 133937 |
| พัก 3 คืน  | 95821  |
| พัก  4 คืน | 47817  |
| พัก 5 คืน  | 20845  |
| พัก  6 คืน | 9776   |
| พัก 7 คืน  | 7399   |
| พัก  8 คืน | 2502   |
| พัก 9 คืน  | 1293   |
| ...              | ...    |

มีห้องพัก ห้องสวีต สตูดิโอ อพาร์ตเมนต์ และอื่น ๆ หลากหลายประเภท ทั้งหมดมีความหมายใกล้เคียงกันโดยประมาณและไม่เกี่ยวข้องกับคุณ ดังนั้นให้นำออกจากการพิจารณา

| ประเภทห้อง                  | จำนวน |
| ----------------------------- | ----- |
| ห้องเตียงใหญ่                   | 35207 |
| ห้องเตียงใหญ่แบบมาตรฐาน         | 32248 |
| ห้องเตียงใหญ่แบบซูพีเรียร์          | 31393 |
| ห้องเตียงใหญ่แบบดีลักซ์           | 24823 |
| ห้องเตียงใหญ่หรือเตียงแฝด           | 22393 |
| ห้องเตียงใหญ่หรือเตียงแฝดแบบมาตรฐาน | 17483 |
| ห้องเตียงใหญ่แบบคลาสสิก           | 16989 |
| ห้องเตียงใหญ่หรือเตียงแฝดแบบซูพีเรียร์ | 13570 |

ท้ายที่สุด และเป็นเรื่องที่น่ายินดี (เพราะแทบไม่ต้องประมวลผลมากเลย)คุณจะเหลือแท็กต่อไปนี้ *ที่มีประโยชน์* :

| แท็ก                                           | จำนวน  |
| --------------------------------------------- | ------ |
| ท่องเที่ยวเพื่อพักผ่อน                                  | 417778 |
| คู่รัก                                        | 252294 |
| เดินทางคนเดียว                                | 108545 |
| เดินทางเพื่อธุรกิจ                                 | 82939  |
| กลุ่ม (รวมกับผู้เดินทางที่มากับเพื่อน) | 67535  |
| ครอบครัวที่มีเด็กเล็ก                    | 61015  |
| ครอบครัวที่มีเด็กโต                   | 26349  |
| นำสัตว์เลี้ยงมาด้วย                                   | 1405   |

คุณอาจโต้แย้งได้ว่า `Travellers with friends` เหมือนกับ `Group` ไม่มากก็น้อย และการรวมสองรายการเข้าด้วยกันดังที่แสดงไว้ข้างต้นก็สมเหตุสมผล โค้ดสำหรับระบุแท็กที่ถูกต้องอยู่ใน [โน้ตบุ๊ก Tags](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/5-Hotel-Reviews-2/solution/1-notebook.ipynb).

ขั้นตอนสุดท้ายคือสร้างคอลัมน์ใหม่สำหรับแท็กแต่ละรายการ จากนั้น สำหรับแถวรีวิวแต่ละแถว หากคอลัมน์ `Tag` ตรงกับคอลัมน์ใหม่คอลัมน์ใดคอลัมน์หนึ่ง ให้เพิ่มค่า 1 หากไม่ตรง ให้เพิ่มค่า 0 ผลลัพธ์สุดท้ายจะแสดงจำนวนผู้รีวิวที่เลือกโรงแรมนี้ (โดยรวม) เช่น เลือกเพื่อเดินทางธุรกิจหรือพักผ่อน หรือเดินทางพร้อมสัตว์เลี้ยง ซึ่งเป็นข้อมูลที่มีประโยชน์เมื่อแนะนำโรงแรม

```python
# Process the Tags into new columns
# The file Hotel_Reviews_Tags.py, identifies the most important tags
# Leisure trip, Couple, Solo traveler, Business trip, Group combined with Travelers with friends, 
# Family with young children, Family with older children, With a pet
df["Leisure_trip"] = df.Tags.apply(lambda tag: 1 if "Leisure trip" in tag else 0)
df["Couple"] = df.Tags.apply(lambda tag: 1 if "Couple" in tag else 0)
df["Solo_traveler"] = df.Tags.apply(lambda tag: 1 if "Solo traveler" in tag else 0)
df["Business_trip"] = df.Tags.apply(lambda tag: 1 if "Business trip" in tag else 0)
df["Group"] = df.Tags.apply(lambda tag: 1 if "Group" in tag or "Travelers with friends" in tag else 0)
df["Family_with_young_children"] = df.Tags.apply(lambda tag: 1 if "Family with young children" in tag else 0)
df["Family_with_older_children"] = df.Tags.apply(lambda tag: 1 if "Family with older children" in tag else 0)
df["With_a_pet"] = df.Tags.apply(lambda tag: 1 if "With a pet" in tag else 0)

```

### บันทึกไฟล์ของคุณ

สุดท้าย บันทึกชุดข้อมูลในสถานะปัจจุบันโดยใช้ชื่อใหม่

```python
df = df.drop(["Review_Total_Negative_Word_Counts", "Review_Total_Positive_Word_Counts", "days_since_review", "Total_Number_of_Reviews_Reviewer_Has_Given"], axis = 1)

# Saving new data file with calculated columns
print("Saving results to Hotel_Reviews_Filtered.csv")
df.to_csv(r'../data/Hotel_Reviews_Filtered.csv', index = False)
```

## การดำเนินการวิเคราะห์ความรู้สึก

ในส่วนสุดท้ายนี้ คุณจะใช้การวิเคราะห์ความรู้สึกกับคอลัมน์รีวิวและบันทึกผลลัพธ์ลงในชุดข้อมูล

## แบบฝึกหัด: โหลดและบันทึกข้อมูลที่ผ่านการคัดกรอง

โปรดทราบว่าตอนนี้คุณกำลังโหลดชุดข้อมูลที่ผ่านการคัดกรองและบันทึกไว้ในส่วนก่อนหน้า **ไม่ใช่** ชุดข้อมูลต้นฉบับ

```python
import time
import pandas as pd
import nltk as nltk
from nltk.corpus import stopwords
from nltk.sentiment.vader import SentimentIntensityAnalyzer
nltk.download('vader_lexicon')

# Load the filtered hotel reviews from CSV
df = pd.read_csv('../../data/Hotel_Reviews_Filtered.csv')

# You code will be added here


# Finally remember to save the hotel reviews with new NLP data added
print("Saving results to Hotel_Reviews_NLP.csv")
df.to_csv(r'../data/Hotel_Reviews_NLP.csv', index = False)
```

### การนำคำหยุดออก

หากคุณเรียกใช้การวิเคราะห์ความรู้สึกกับคอลัมน์รีวิวเชิงลบและเชิงบวก อาจใช้เวลานาน เมื่อทดสอบบนแล็ปท็อปทดสอบประสิทธิภาพสูงที่มี CPU รวดเร็ว ใช้เวลา 12 - 14 นาที ขึ้นอยู่กับไลบรารีวิเคราะห์ความรู้สึกที่ใช้ ซึ่งถือว่า (ค่อนข้าง) นาน จึงควรตรวจสอบว่าสามารถเร่งให้เร็วขึ้นได้หรือไม่ 

ขั้นตอนแรกคือการนำคำหยุดออก หรือคำภาษาอังกฤษทั่วไปที่ไม่เปลี่ยนความรู้สึกของประโยคออก การนำคำเหล่านี้ออกควรทำให้การวิเคราะห์ความรู้สึกเร็วขึ้นโดยไม่ลดความแม่นยำ (เพราะคำหยุดไม่ส่งผลต่อความรู้สึก แต่ทำให้การวิเคราะห์ช้าลง). 

รีวิวเชิงลบที่ยาวที่สุดมี 395 คำ แต่เมื่อนำคำหยุดออกแล้วจะเหลือ 195 คำ

การนำคำหยุดออกยังเป็นการดำเนินการที่รวดเร็วด้วย การนำคำหยุดออกจากคอลัมน์รีวิว 2 คอลัมน์ซึ่งมีข้อมูล 515,000 แถว ใช้เวลา 3.3 วินาทีบนอุปกรณ์ทดสอบ ระยะเวลาอาจมากหรือน้อยกว่านี้เล็กน้อย ขึ้นอยู่กับความเร็ว CPU ของอุปกรณ์ RAM การมี SSD หรือไม่ และปัจจัยอื่น ๆ เนื่องจากการดำเนินการนี้ใช้เวลาไม่นาน หากช่วยลดเวลาการวิเคราะห์ความรู้สึกได้ ก็คุ้มค่าที่จะทำ

```python
from nltk.corpus import stopwords

# Load the hotel reviews from CSV
df = pd.read_csv("../../data/Hotel_Reviews_Filtered.csv")

# Remove stop words - can be slow for a lot of text!
# Ryan Han (ryanxjhan on Kaggle) has a great post measuring performance of different stop words removal approaches
# https://www.kaggle.com/ryanxjhan/fast-stop-words-removal # using the approach that Ryan recommends
start = time.time()
cache = set(stopwords.words("english"))
def remove_stopwords(review):
    text = " ".join([word for word in review.split() if word not in cache])
    return text

# Remove the stop words from both columns
df.Negative_Review = df.Negative_Review.apply(remove_stopwords)   
df.Positive_Review = df.Positive_Review.apply(remove_stopwords)
```

### การวิเคราะห์ความรู้สึก

ตอนนี้คุณควรคำนวณการวิเคราะห์ความรู้สึกสำหรับคอลัมน์รีวิวเชิงลบและเชิงบวกทั้งสองคอลัมน์ แล้วจัดเก็บผลลัพธ์ไว้ในคอลัมน์ใหม่ 2 คอลัมน์ วิธีทดสอบผลการวิเคราะห์ความรู้สึกคือเปรียบเทียบกับคะแนนที่ผู้รีวิวให้ไว้สำหรับรีวิวเดียวกัน ตัวอย่างเช่น หากระบบวิเคราะห์ความรู้สึกมองว่ารีวิวเชิงลบมีความรู้สึกเป็น 1 (ซึ่งหมายถึงความรู้สึกเชิงบวกอย่างยิ่ง) และรีวิวเชิงบวกมีคะแนนความรู้สึกเป็น 1 แต่ผู้รีวิวให้คะแนนโรงแรมต่ำที่สุดเท่าที่จะเป็นไปได้ แสดงว่าข้อความรีวิวไม่ตรงกับคะแนน หรือเครื่องมือวิเคราะห์ความรู้สึกอาจระบุความรู้สึกไม่ถูกต้อง คุณควรคาดไว้ได้ว่าคะแนนความรู้สึกบางรายการจะผิดพลาดอย่างสิ้นเชิง และมักอธิบายได้ เช่น รีวิวอาจประชดอย่างรุนแรงว่า "แน่นอนว่าฉันชอบมากที่ได้นอนในห้องที่ไม่มีเครื่องทำความร้อน" แล้วเครื่องมือวิเคราะห์ความรู้สึกกลับคิดว่าเป็นความรู้สึกเชิงบวก ทั้งที่มนุษย์อ่านก็รู้ว่าเป็นการประชด 

NLTK มีเครื่องมือวิเคราะห์ความรู้สึกหลายแบบให้ทดลองเรียนรู้ และคุณสามารถสลับใช้แล้วดูได้ว่าความรู้สึกที่วิเคราะห์ได้แม่นยำมากน้อยเพียงใด ในที่นี้ใช้การวิเคราะห์ความรู้สึก VADER

> Hutto, C.J. และ Gilbert, E.E. (2014). VADER: โมเดลแบบอิงกฎที่เรียบง่ายสำหรับการวิเคราะห์ความรู้สึกของข้อความบนโซเชียลมีเดีย ในการประชุมนานาชาติครั้งที่แปดว่าด้วยเว็บบล็อกและโซเชียลมีเดีย (ICWSM-14). แอนอาร์เบอร์ รัฐมิชิแกน มิถุนายน 2014

```python
from nltk.sentiment.vader import SentimentIntensityAnalyzer

# Create the vader sentiment analyser (there are others in NLTK you can try too)
vader_sentiment = SentimentIntensityAnalyzer()
# Hutto, C.J. & Gilbert, E.E. (2014). VADER: A Parsimonious Rule-based Model for Sentiment Analysis of Social Media Text. Eighth International Conference on Weblogs and Social Media (ICWSM-14). Ann Arbor, MI, June 2014.

# There are 3 possibilities of input for a review:
# It could be "No Negative", in which case, return 0
# It could be "No Positive", in which case, return 0
# It could be a review, in which case calculate the sentiment
def calc_sentiment(review):    
    if review == "No Negative" or review == "No Positive":
        return 0
    return vader_sentiment.polarity_scores(review)["compound"]    
```

เมื่อถึงช่วงหลังของโปรแกรมและคุณพร้อมที่จะคำนวณความรู้สึกแล้ว คุณสามารถนำไปใช้กับรีวิวแต่ละรายการได้ดังนี้:

```python
# Add a negative sentiment and positive sentiment column
print("Calculating sentiment columns for both positive and negative reviews")
start = time.time()
df["Negative_Sentiment"] = df.Negative_Review.apply(calc_sentiment)
df["Positive_Sentiment"] = df.Positive_Review.apply(calc_sentiment)
end = time.time()
print("Calculating sentiment took " + str(round(end - start, 2)) + " seconds")
```

การดำเนินการนี้ใช้เวลาประมาณ 120 วินาทีบนคอมพิวเตอร์ของฉัน แต่เวลาจะแตกต่างกันไปในแต่ละเครื่อง หากต้องการพิมพ์ผลลัพธ์ออกมาและตรวจดูว่าค่าความรู้สึกตรงกับรีวิวหรือไม่:

```python
df = df.sort_values(by=["Negative_Sentiment"], ascending=True)
print(df[["Negative_Review", "Negative_Sentiment"]])
df = df.sort_values(by=["Positive_Sentiment"], ascending=True)
print(df[["Positive_Review", "Positive_Sentiment"]])
```

สิ่งสุดท้ายที่ต้องทำกับไฟล์ก่อนนำไปใช้ในชาเลนจ์คือบันทึกไฟล์! คุณควรพิจารณาจัดเรียงคอลัมน์ใหม่ทั้งหมดด้วย เพื่อให้ทำงานได้สะดวก (สำหรับมนุษย์ นี่เป็นเพียงการเปลี่ยนแปลงด้านรูปลักษณ์).

```python
# Reorder the columns (This is cosmetic, but to make it easier to explore the data later)
df = df.reindex(["Hotel_Name", "Hotel_Address", "Total_Number_of_Reviews", "Average_Score", "Reviewer_Score", "Negative_Sentiment", "Positive_Sentiment", "Reviewer_Nationality", "Leisure_trip", "Couple", "Solo_traveler", "Business_trip", "Group", "Family_with_young_children", "Family_with_older_children", "With_a_pet", "Negative_Review", "Positive_Review"], axis=1)

print("Saving results to Hotel_Reviews_NLP.csv")
df.to_csv(r"../data/Hotel_Reviews_NLP.csv", index = False)
```

คุณควรเรียกใช้โค้ดทั้งหมดของ [โน้ตบุ๊กการวิเคราะห์](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/5-Hotel-Reviews-2/solution/3-notebook.ipynb) (หลังจากเรียกใช้ [โน้ตบุ๊กการกรอง](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/5-Hotel-Reviews-2/solution/1-notebook.ipynb) เพื่อสร้างไฟล์ Hotel_Reviews_Filtered.csv).

สรุปขั้นตอนมีดังนี้:

1. ไฟล์ชุดข้อมูลต้นฉบับ **Hotel_Reviews.csv** ได้รับการสำรวจในบทเรียนก่อนหน้าด้วย [โน้ตบุ๊กสำรวจข้อมูล](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/4-Hotel-Reviews-1/solution/notebook.ipynb)
2. Hotel_Reviews.csv ถูกกรองด้วย [โน้ตบุ๊กการกรอง](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/5-Hotel-Reviews-2/solution/1-notebook.ipynb) ซึ่งได้ผลลัพธ์เป็น **Hotel_Reviews_Filtered.csv**
3. Hotel_Reviews_Filtered.csv ถูกประมวลผลด้วย [โน้ตบุ๊กวิเคราะห์ความรู้สึก](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/5-Hotel-Reviews-2/solution/3-notebook.ipynb) ซึ่งได้ผลลัพธ์เป็น **Hotel_Reviews_NLP.csv**
4. ใช้ Hotel_Reviews_NLP.csv ในชาเลนจ์ NLP ด้านล่าง

### สรุป

เมื่อเริ่มต้น คุณมีชุดข้อมูลที่ประกอบด้วยคอลัมน์และข้อมูล แต่ไม่สามารถตรวจสอบหรือใช้ข้อมูลทั้งหมดได้ คุณได้สำรวจข้อมูล กรองสิ่งที่ไม่ต้องการออก แปลงแท็กให้เป็นสิ่งที่มีประโยชน์ คำนวณค่าเฉลี่ยของคุณเอง เพิ่มคอลัมน์ความรู้สึก และหวังว่าคุณจะได้เรียนรู้สิ่งที่น่าสนใจเกี่ยวกับการประมวลผลข้อความธรรมชาติ

## [แบบทดสอบหลังเรียน](https://ff-quizzes.netlify.app/en/ml/quiz/40)

## ชาเลนจ์

เมื่อวิเคราะห์ความรู้สึกของชุดข้อมูลแล้ว ลองดูว่าคุณสามารถใช้กลยุทธ์ที่ได้เรียนรู้ในหลักสูตรนี้ (เช่น การจัดกลุ่ม?) เพื่อระบุรูปแบบของความรู้สึกได้หรือไม่ 

## ทบทวนและศึกษาด้วยตนเอง

เรียน [โมดูล Learn นี้](https://docs.microsoft.com/en-us/learn/modules/classify-user-feedback-with-the-text-analytics-api/?WT.mc_id=academic-77952-leestott) เพื่อเรียนรู้เพิ่มเติมและใช้เครื่องมืออื่น ๆ ในการสำรวจความรู้สึกในข้อความ
## งานที่ได้รับมอบหมาย 

[ลองใช้ชุดข้อมูลอื่น](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**ปฏิเสธความรับผิดชอบ**:
เอกสารนี้ได้รับการแปลโดยใช้บริการแปลภาษา AI [Co-op Translator](https://github.com/Azure/co-op-translator) ขณะที่เราพยายามให้ความถูกต้อง โปรดทราบว่าการแปลโดยอัตโนมัติอาจมีข้อผิดพลาดหรือความไม่ถูกต้อง เอกสารต้นฉบับในภาษาต้นทางควรถูกพิจารณาเป็นแหล่งข้อมูลที่เชื่อถือได้ สำหรับข้อมูลที่สำคัญ แนะนำให้ใช้การแปลโดยมนุษย์มืออาชีพ เราไม่รับผิดชอบต่อความเข้าใจผิดหรือการตีความที่ผิดพลาดที่เกิดขึ้นจากการใช้การแปลนี้
<!-- CO-OP TRANSLATOR DISCLAIMER END -->