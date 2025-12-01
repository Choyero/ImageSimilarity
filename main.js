//const terminal = require("child_process").spawn("bash");

// function execImgSimilarity(path1, path2) {
//   terminal.stdin.write("./dist/imgcmp " + path1 + " " + path2 + " \n");
//   terminal.stdin.end();
// }

function getCurrentDocumentPath() {
  try {
    // Check if there's an active document
    if (app.documents.length > 0) {
      var doc = app.activeDocument;

      // Check if the document has been saved (has a file path)
      if (doc.saved) {
        // Get the full file path
        var filePath = doc.fullName.fsName;
        return filePath;
      } else {
        // Document hasn't been saved yet
        alert("The current document hasn't been saved yet.");
        return null;
      }
    } else {
      // No documents are open
      alert("No documents are currently open.");
      return null;
    }
  } catch (error) {
    alert("Error getting document path: " + error.message);
    return null;
  }
}

// NEW: Export current document as temporary image for comparison
function exportCurrentDocumentForComparison() {
  try {
    if (app.documents.length === 0) {
      alert("No documents are currently open.");
      return null;
    }

    var doc = app.activeDocument;

    // Create a temporary file path
    var tempFolder = Folder.temp;
    var tempFileName = "photoshop_current_" + new Date().getTime() + ".jpg";
    var tempFile = new File(tempFolder + "/" + tempFileName);

    // JPEG export options
    var jpegOptions = new JPEGSaveOptions();
    jpegOptions.quality = 10; // High quality for accurate comparison
    jpegOptions.embedColorProfile = true;
    jpegOptions.formatOptions = FormatOptions.STANDARDBASELINE;
    jpegOptions.matte = MatteType.NONE;

    // Export as JPEG
    doc.exportDocument(tempFile, ExportType.SAVEFORWEB, jpegOptions);

    return tempFile.fsName;
  } catch (error) {
    alert("Error exporting current document: " + error.message);
    return null;
  }
}

// NEW: Get current document as PNG (alternative)
function exportCurrentDocumentAsPNG() {
  try {
    if (app.documents.length === 0) {
      alert("No documents are currently open.");
      return null;
    }

    var doc = app.activeDocument;

    // Create a temporary file path
    var tempFolder = Folder.temp;
    var tempFileName = "photoshop_current_" + new Date().getTime() + ".png";
    var tempFile = new File(tempFolder + "/" + tempFileName);

    // PNG export options
    var pngOptions = new PNGSaveOptions();
    pngOptions.compression = 6; // Good balance of quality/size
    pngOptions.interlaced = false;

    // Export as PNG
    doc.exportDocument(tempFile, ExportType.SAVEFORWEB, pngOptions);

    return tempFile.fsName;
  } catch (error) {
    alert("Error exporting current document: " + error.message);
    return null;
  }
}

// NEW: Save a flattened copy for comparison
function saveCurrentDocumentFlattened() {
  try {
    if (app.documents.length === 0) {
      alert("No documents are currently open.");
      return null;
    }

    var doc = app.activeDocument;

    // Duplicate the document to avoid modifying the original
    var dupDoc = doc.duplicate("TempForComparison");

    // Flatten the duplicate
    dupDoc.flatten();

    // Create a temporary file path
    var tempFolder = Folder.temp;
    var tempFileName = "photoshop_flattened_" + new Date().getTime() + ".jpg";
    var tempFile = new File(tempFolder + "/" + tempFileName);

    // JPEG save options
    var jpegOptions = new JPEGSaveOptions();
    jpegOptions.quality = 10;
    jpegOptions.embedColorProfile = true;

    // Save the flattened version
    dupDoc.saveAs(tempFile, jpegOptions);

    // Close the duplicate document
    dupDoc.close(SaveOptions.DONOTSAVECHANGES);

    return tempFile.fsName;
  } catch (error) {
    alert("Error saving flattened document: " + error.message);
    return null;
  }
}

// Usage examples:
var currentPath = getCurrentDocumentPath();
if (currentPath) {
  alert("Current document path: " + currentPath);
} else {
  // If document isn't saved, export it temporarily
  var exportedPath = exportCurrentDocumentForComparison();
  if (exportedPath) {
    alert("Exported current document to: " + exportedPath);
    // Now you can use exportedPath with your image comparison tool
  }
}
