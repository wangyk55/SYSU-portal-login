# SYSU-portal-login

[![License: MITNC-1.0](https://img.shields.io/badge/License-MITNC--1.0-red.svg)](LICENSE)

[License scope and third-party notices](LICENSE-NOTICES.md)

## Environment Required
- selenium
- opencv
- base64
- numpy
## Run
Set path in ***SVM_Train.py*** and put captcha dataset in it, then train SVM until you get a model "***/svm.dat".

Set path in the 13 line of main.py to your "svm.dat" file. 

Put ***main.py*** and ***SVM_Train*** in the **same folder** and then run ***main.py***.
