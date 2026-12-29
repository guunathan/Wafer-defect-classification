# ตรวจตำหนิ SEM: เทรน เปรียบเทียบ และทดลองโมเดลบนเว็บ local

หน้าเว็บสุ่มรูปจาก validate set ให้โมเดลที่ดีที่สุดทำนาย พร้อมจับเวลา และแสดงผลการเทรนของทุกโมเดลแบบเรียลไทม์

```
index.html              หน้าเว็บ
colab_train.ipynb       เทรนบน Google Colab (มี GPU)
requirements.txt        ไลบรารีที่ใช้
data/
  carinthia.csv         label ของแต่ละรูป
  images/*.jpg          รูป
  masks/*.png           mask ของตำหนิ (จาก Carinthia-S)
  splits.csv            ผลการแบ่ง train/val/test
model/                  โมเดลละ 1 ไฟล์
  resnet50.py           baseline
  vit.py  dinov3.py  yolo26.py  unet.py  rf_detr.py  sam_3.py
  common.py             ส่วนที่ใช้ร่วมกัน: อ่านข้อมูล ลูปเทรน การวัดผล
python/
  server.py             เว็บ
  split_data.py         แบ่งข้อมูล 70/15/15
  train_all.py          เทรนหลายโมเดลต่อกัน
  final_test.py         วัดผลบน test set ครั้งเดียวตอนจบ
runs/<โมเดล>/           ผลการเทรนและน้ำหนักโมเดล
cpp/                    เว็บฉบับ C++ (สุ่มรูปอย่างเดียว)
```

คำสั่งทั้งหมดรันใน Command Prompt จากโฟลเดอร์นี้

## 1. ติดตั้ง (ครั้งเดียว)

```
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python python\split_data.py
```

## 2. เปิดเว็บ

```
.venv\Scripts\python python\server.py
```

เปิด http://127.0.0.1:8000 หยุดด้วย `Ctrl+C`

## 3. เทรน

เปิด Command Prompt อีกหน้าต่าง แล้วดูความคืบหน้าบนหน้าเว็บได้เลย

```
.venv\Scripts\python -m model.resnet50                  เทรนตัวเดียว
.venv\Scripts\python python\train_all.py dinov3 vit      เทรนหลายตัวต่อกัน
```

ปรับได้ด้วย `--epochs`, `--samples` (จำนวนรูปต่อ epoch), `--batch`, `--size`
การเทรนซ้ำจะเขียนทับผลเดิมของโมเดลนั้น

ถ้าเครื่องไม่มี GPU ให้ใช้ `colab_train.ipynb` แล้วคัดลอกโฟลเดอร์ `runs` กลับมาวางที่นี่
SAM 3 ต้องขอสิทธิ์ที่ https://huggingface.co/facebook/sam3 ก่อน

## 4. สรุปผล

โมเดลหลักคือตัวที่ macro-F1 บน validate สูงสุด เมื่อเทรนครบแล้ววัดบน test ครั้งเดียว

```
.venv\Scripts\python python\final_test.py
```

## 5. ตรวจว่า C++ พร้อมหรือยัง (Windows)

VS Code เป็นแค่โปรแกรมแก้โค้ด ตัวที่แปลงโค้ด C++ เป็นโปรแกรมคือ compiler ซึ่งต้องติดตั้งแยก

1. กด Start พิมพ์ `developer` แล้วเปิด **Developer PowerShell for VS** (หรือ Developer Command Prompt) ถ้าค้นไม่เจอ แปลว่ายังไม่ได้ติดตั้ง
2. พิมพ์ทีละบรรทัด

   ```
   cl
   cmake --version
   ```

   - `cl` ขึ้น `Microsoft (R) C/C++ Optimizing Compiler Version ...` แปลว่ามี compiler แล้ว
   - `cmake --version` ขึ้นเลขเวอร์ชัน แปลว่ามีตัวช่วย build แล้ว
3. ใน VS Code กด `Ctrl+Shift+X` ค้นหา `C/C++` ของ Microsoft ถ้าขึ้นปุ่ม Install แปลว่ายังไม่มี ให้กดติดตั้ง

ถ้าข้อ 1 หรือ 2 ไม่ผ่าน: ดาวน์โหลด **Build Tools for Visual Studio** จาก https://visualstudio.microsoft.com/downloads/ ตอนติดตั้งติ๊ก **Desktop development with C++** แล้วเริ่มข้อ 1 ใหม่

macOS: เปิด Terminal พิมพ์ `clang++ --version` ถ้าไม่มีให้รัน `xcode-select --install` ส่วน CMake ติดตั้งด้วย `brew install cmake`

## 6. รันฝั่ง C++

Windows ให้พิมพ์ใน Developer PowerShell หน้าต่างเดิม (ใช้ `cd` เข้ามาที่โฟลเดอร์นี้ก่อน)

```
cmake -S cpp -B cpp/build
cmake --build cpp/build --config Release
.\cpp\build\server.exe
```

macOS หรือ Linux เปลี่ยนบรรทัดสุดท้ายเป็น `./cpp/build/server`

เปิด http://127.0.0.1:8001 ถ้าแก้ `server.cpp` ต้องรันบรรทัดที่ 2 ใหม่ทุกครั้ง เพราะ C++ ต้องแปลงโค้ดเป็นโปรแกรมก่อน ส่วน Python แก้แล้วรันได้เลย

## ถ้ารูปอยู่ที่อื่น

ใส่ path ของโฟลเดอร์รูปต่อท้าย เช่น

```
.venv\Scripts\python python\server.py "D:/my-data/images"
.\cpp\build\server.exe "D:/my-data/images"
```

## ที่มาของข้อมูล

- รูปและ label: Carinthia dataset (CC BY 4.0) https://zenodo.org/records/10715190
- mask: Carinthia-S dataset (CC BY 4.0) https://zenodo.org/records/16895427
