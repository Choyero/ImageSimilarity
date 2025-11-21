#!/bin/bash
pip install -r requirements.txt
pyinstaller --onefile --name imgcmp --add-data "weights:weights" imgcmp.py
echo "Binary ready in dist/imgcmp"
