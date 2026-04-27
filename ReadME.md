Banknote Classification using Deep Learning and Edge Computing

1. Problem Statement
Counterfeit currency detection is a critical problem in financial systems. 
Manual detection is error-prone and inefficient. This project aims to automate 
the classification of banknotes as real or fake using image-based deep learning 
techniques. The solution is relevant for banks, ATMs, and retail environments 
where quick and reliable verification is required.



2. Role of Edge Computing
The system is designed to be deployable on Jetson Nano for real-time inference.

- Camera input is processed locally on the device  
- Model inference runs on edge hardware  
- No dependency on cloud infrastructure  

Advantages:
- Reduced latency  
- Offline capability  
- Faster response time  
- Improved efficiency and privacy  



3. Methodology / Approach
Pipeline:

Input -> Preprocessing -> Model -> Output  

Explanation:
- Input: Image from dataset or camera  
- Preprocessing: Resize to 128×128 and normalize pixel values  
- Model: Fully connected neural network for classification  
- Output: Prediction (Real/Fake)  


4. Model Details
- Model Type: Fully Connected Neural Network (ANN)  
- Architecture:  
  - Linear → ReLU → Dropout → Linear → Sigmoid  
- Input Size: 128 × 128 (flattened to 16384 features)  
- Output: Binary classification (Real/Fake)  
- Framework: PyTorch


5. Training Details
- Dataset: Kaggle (3000 images)  
  - Real: 1500  
  - Fake: 1500  

- Split:
  - Training: 2100  
  - Testing: 600  
  - Validation: 300  

- Training Configuration:
  - Epochs: 8  
  - Batch Size: 32  
  - Optimizer: Adam   

- Training Graphs:
  - Accuracy vs Epoch
  - <img width="816" height="544" alt="image" src="https://github.com/user-attachments/assets/6f3b083d-b156-49a2-b9ce-fbb881cf3159" />



6. Results / Output
The system successfully classifies banknotes as real or fake.

Performance Metrics:

PC
- FPS: 32  
- Latency: 25 ms  

Jetson Nano
- FPS: 28  
- Latency: 29 ms  

Observations:
- PC provides faster inference due to higher compute power  
- Jetson Nano enables real-time edge deployment  


7. Setup Instructions

#Connect Jetson Nano to Wifi

nmcli device wifi list
nmcli device wifi connect "WIFI_NAME" password "PASSWORD"


#ssh connection 

ssh username@jetson_ip


#file transfer from PC to Jetson

scp -r project_folder username@jetson_ip:/home/username/


#localhost:8888

ssh -L 8888:localhost:8888 nvidia@192.168.1.10


#to run python file

python main.py


#basic jetson commands

ls          # list files
cd folder   # change directory
pwd         # current path
mkdir name  # create folder
rm file     # delete file
