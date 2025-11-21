# Image Similarity Comparison Tool

This tool compares two images using a combination of LPIPS (Learned Perceptual Image Patch Similarity), SSIM (Structural Similarity Index), and color histogram distance metrics to determine image similarity.

## Features

- **LPIPS**: Perceptual similarity using a pre-trained neural network
- **SSIM**: Structural similarity comparison
- **Color Histogram**: Color distribution comparison
- **Combined Scoring**: Weighted combination of all metrics
- **Pass/Partial/Fail Results**: Automatic categorization based on similarity score
- **JSON Output**: Optional structured output format

## Installation & Setup

### Prerequisites

- Python 3.7 or higher
- pip package manager

### Install Dependencies

```bash
pip install -r requirements.txt
```

Required packages:

- torch
- torchvision
- lpips
- scikit-image
- opencv-python
- numpy

## Usage

### Option 1: Running the Python Script

```bash
python imgcmp.py <reference_image> <candidate_image> [--json]
```

**Examples:**

```bash
# Basic comparison
python imgcmp.py ./images/flower1.jpg ./images/flower2.jpg

# JSON output
python imgcmp.py ./images/flower1.jpg ./images/flower2.jpg --json
```

### Option 2: Using the Standalone Binary

First, build the binary:

```bash
./build.sh
```

Then run the binary:

```bash
./dist/imgcmp <reference_image> <candidate_image> [--json]
```

**Examples:**

```bash
# Basic comparison
./dist/imgcmp ./images/flower1.jpg ./images/flower2.jpg

# JSON output
./dist/imgcmp ./images/flower1.jpg ./images/flower2.jpg --json
```

## Command Line Arguments

- `answer`: Path to the reference/answer image
- `candidate`: Path to the candidate image to compare
- `--json`: (Optional) Output results in JSON format instead of human-readable format

## Output

### Standard Output

```
LPIPS: 0.1234
SSIM: 0.8765
HistDist: 0.123456
FinalScore: 0.0987
PASS
```

### JSON Output (with --json flag)

```json
{
  "lpips": 0.1234,
  "ssim": 0.8765,
  "hist_dist": 0.123456,
  "final_score": 0.0987,
  "result": "PASS"
}
```

## Scoring & Results

The tool calculates a combined score using weighted metrics:

- **60%** - Inverse SSIM (1 - SSIM)
- **35%** - LPIPS score
- **5%** - Normalized histogram distance

### Result Categories

- **PASS**: Final score ≤ 0.08 (images are very similar)
- **PARTIAL**: Final score ≤ 0.16 (images are somewhat similar)
- **FAIL**: Final score > 0.16 (images are significantly different)

## Building the Binary

To create a standalone executable:

```bash
./build.sh
```

This will:

1. Install required dependencies
2. Use PyInstaller to create a single-file executable
3. Place the binary in `dist/imgcmp`

The binary includes all dependencies and can be distributed without requiring Python installation on the target machine.

## File Structure

```
.
├── imgcmp.py          # Main Python script
├── requirements.txt   # Python dependencies
├── build.sh          # Build script for creating binary
├── weights/          # Pre-trained model weights
│   └── squeeze.pth
├── images/           # Sample images
│   ├── flower1.jpg
│   └── flower2.jpg
└── dist/            # Built binary (after running build.sh)
    └── imgcmp
```

## Technical Details

- Images are automatically resized to 512x512 pixels for comparison
- The tool uses CPU-only processing (no GPU required)
- Supports common image formats (JPEG, PNG, etc.)
- The LPIPS model uses the SqueezeNet architecture for perceptual similarity

## Troubleshooting

### Common Issues

1. **"Could not read image" error**: Ensure the image path is correct and the file is a valid image format
2. **Missing dependencies**: Run `pip install -r requirements.txt` to install all required packages
3. **Binary not found**: Run `./build.sh` to create the executable binary

### Performance Notes

- First run may be slower due to model loading
- Subsequent comparisons are faster as the model stays in memory
- Processing time depends on system performance but typically takes 1-3 seconds per comparison
