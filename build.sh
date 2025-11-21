#!/bin/bash
pip install -r requirements.txt
pyinstaller --onefile --name imgcmp imgcmp.py
echo "Binary ready in dist/imgcmp"
