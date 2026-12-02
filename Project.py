#FIX1: Added run instructions (dependencies, dataset paths, execution), which the project PDF requires inside the .py file.
"""
EECS 700 - Developing a Lightweight Face Recognition System (binary templates + Hamming distance)

Dependencies (Python 3.9 - 3.11):
    pip install numpy pandas matplotlib pillow onnxruntime insightface
    Windows only: install "Microsoft C++ Build Tools" (workload "Desktop development with C++") before installing insightface.
    The pre-trained buffalo_l model (ArcFace-ResNet50, ~280 MB) downloads automatically to ~/.insightface/models on the first run.

Dataset paths:
    Extract GallerySet.rar and ProbeSet.rar. Images must be named like subject001_img1.jpg.
    Either edit the two default paths (galleryset and probeset) near the bottom half of this file,
    or pass both folders on the command line (see Execution).

Execution:
    python Project.py
    python Project.py /path/to/GallerySet /path/to/ProbeSet

Outputs (written to the folder you run the script from):
    GallerySet_embedding.csv, ProbeSet_embedding.csv    raw 512-D ArcFace features (Q1)
    GallerySet_binary.csv, ProbeSet_binary.csv          512-bit binary templates (Task 1 / Q2)
    ScoreMatrixA.csv                                    3976 x 994 Hamming distance score matrix (Task 2)
    Histogram.png                                       genuine vs impostor distributions (Task 3)
    CumulativeMatchCharacteristicCurve.png              CMC curve (Task 5 / Q3)
    ReceiverOperatingCharacteristicCurve.png, ErrorRateCurves.png    ROC curve and EER (Task 6 / Q4)
    ScoreMatrixImg2..5.csv, Histogram2..5.png           994 x 994 per-condition matrices and plots (Q7)
    d', rank-1, EER and the per-condition d' values are printed to the terminal.
"""
import numpy as np #This line uses and imports the modules of Numpy for performing and calculating mathematical operations.
import pandas as pd #This line uses and imports the modules of Pandas for collecting and organizing required data.
import matplotlib.pyplot as plt #This line uses and imports the modules of Matplotlib for creating and displaying graphs.
import re #This line uses and imports the modules of RE for searching and matching regular expressions.
from pathlib import Path #This line uses and imports the modules of Pathlib for using and managing paths of huge datasets.
from PIL import Image #This line uses and imports the modules of PIL for opening and manipulating images from huge datasets.
from insightface.app import FaceAnalysis #This line uses and imports the modules of InsightFace for downloading and accessing the pre-trained Deep Learning model like ArcFace-ResNet50.
import warnings #This line uses and imports the modules of Warnings for ignoring and suppressing the model's warnings during model execution.
import time #This line uses and imports the modules of Time for finding and measuring the execution time and intervals of the code lines.
import sys #FIX1: This line uses and imports the modules of Sys for reading the optional dataset paths from the command line.

#FIX2: The original code only read ".jpg" files, so images saved with any other extension were silently skipped. This set lists every accepted image extension.
imageextensions = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".pgm", ".ppm"} #This line stores the image extensions that are accepted from the Gallery Set and the Probe Set folders.

"""
These 3 lines that are below this multi-line comment define the numerical_sort() function that numerically sorts the images/files of the Gallery Set and the Probe Set folders.
"""
def numerical_sort(path):
    number = [int(part) if part.isdigit() else part.lower() for part in re.split(r'(\d+)', str(path))] #This line uses the re.split() function to handle regular expressions, split the numbers in the images' names, and extract the numbers as integers.
    return number #This line returns the number.

"""
The lines that are below this multi-line comment define the extraction_embeddings() function that uses the images of the Gallery Set and the Probe Set folders and the pre-trained deep learning model like ArcFace-ResNet50 to perform preprocessing methods like color conversion and face cropping and create embedding vectors for every image.
"""
def extraction_embeddings(image_list, mod, setname = "images"):
    embeddings = [] #This line creates an empty list for the embedding vectors.
    allimages = [] #FIX3: This line creates an empty list for the paths of ALL images, because every image now receives a template.
    detectedimages = [] #This line creates an empty list for the image paths if the faces are detected by the detector (directly or after padding).
    fallbackimages = [] #FIX3: This line creates an empty list for the image paths if no face is detected and the whole image is used instead.
    #FIX11: Progress messages, so it is visible that the model is running and roughly how long is left.
    total = len(image_list) #This line stores the number of images of this set.
    loopstart = time.time() #This line records the start time of this set's feature extraction.
    print(f"Extracting features of {total} {setname} ...", flush = True) #This line prints a message when the feature extraction of this set starts.

    #The for-loop extracts the features of every image.
    for count, i in enumerate(image_list, start = 1):
        imagepath = i["path"] #This line uses the image path.
        img = Image.open(imagepath).convert("RGB") #This line open the image and converts it into RGB image.
        img = np.array(img) #This line converts the image into a Numpy array.
        img = img[:, :, ::-1].copy() #This line reverses the image format and creates a copy of the image array for InsightFace format.
        faces = mod.get(img) #This line uses the pre-trained deep learning model to detect faces in images and identifies facial landmarks.
        #FIX3: The original code skipped ("continue") every image without a detected face. That removed its template, so the score matrices
        #      were no longer 3976 x 994 / 994 x 994, the per-condition function crashed, and the CMC genuine scores were misaligned.
        #      Now, if no face is found, the image is padded with a black border and detection is tried again (helps tightly cropped and profile faces).
        if (len(faces) == 0):
            pad = int(0.4 * max(img.shape[:2])) #This line calculates the border size as 40% of the longest image side.
            paddedimg = np.pad(img, ((pad, pad), (pad, pad), (0, 0)), mode = "constant") #This line adds a black border around the image.
            faces = mod.get(paddedimg) #This line runs the face detector again on the padded image.
        #FIX3: If there is still no face, the whole image is resized to 112 x 112 (the ArcFace input size) and passed directly to the recognition model.
        if (len(faces) == 0):
            resized = np.array(Image.fromarray(img).resize((112, 112), Image.BILINEAR)) #This line resizes the whole image to 112 x 112 pixels.
            embedding = mod.models["recognition"].get_feat(resized).flatten() #This line extracts the 512-D features of the whole image with the ArcFace recognition model.
            embedding = embedding / np.linalg.norm(embedding) #This line L2-normalizes the features so they match the normed_embedding of detected faces.
            fallbackimages.append(imagepath) #This line appends or includes the image path in the fallbackimages variable.
        else:
            face = max(faces, key = lambda f: ((f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]))) #This line selects the largest detected face in the box area.
            embedding = face.normed_embedding #This line extracts the normalized embedding vectors of the face.
            detectedimages.append(imagepath) #This line appends or includes the detected images' paths in the detectedimages variable.
        embeddings.append(embedding) #This line appends or includes the embedding vectors in the embeddings variable.
        allimages.append(imagepath) #This line appends or includes every image path in the allimages variable.
        #FIX11: Every 50 images (and at the last image), print the progress, the speed, and the estimated time left.
        if (count % 50 == 0) or (count == total):
            elapsed = time.time() - loopstart #This line calculates the time spent on this set so far.
            remaining = (elapsed / count) * (total - count) #This line estimates the time left from the average time per image.
            print(f"  {setname}: {count}/{total} ({count / total * 100:.1f}%) | {elapsed / count:.2f} sec/image | about {remaining / 60:.1f} min left | fallback so far: {len(fallbackimages)}", flush = True) #This line prints the progress of the feature extraction.
    return (np.array(embeddings), allimages, detectedimages, fallbackimages) #This line returns the embedding vectors in Numpy arrays and 3 lists of image paths.

"""
These 11 lines that are below this multi-line comment define the extraction_ids() function that finds the subject and image IDs.
"""
def extraction_ids(image_paths):
    subjectids = [] #This line creates an empty list for the subject IDs.
    imageids = [] #This line creates an empty list for the image IDs of the respective subjects.
    
    #The for-loop with 5 lines extracts the subject and image IDs from the images' names successfully. 
    for path in image_paths:
        filename = Path(path).stem #This line uses the paths of the images.
        subjectid, imageid = filename.split("_") #This line uses the images' names and the underscore separator to split the subject IDs and image IDs.
        subjectids.append(subjectid) #This line appends or includes the subject IDs in the subjectids variable.
        imageids.append(imageid) #This line appends or includes the image IDs in the imageids variable
    return subjectids, imageids #This line returns the 2 lists of subject IDs and image IDs.
  
"""
These 10 lines that are below this multi-line comment define the binary_csv_results() function that stores original data of embedding vectors in a DataFrame and binary data of embedding vectors in another DataFrame and uses a separate binarization method.
"""  
def binary_csv_results(embeddings, subjectids, imageids, name):
    df = pd.DataFrame(embeddings, columns = [(i+1) for i in range(embeddings.shape[1])]) #This line creates a DataFrame to include the embedding vectors and column labels.
    df.insert(0, "ImageID", imageids) #This line inserts a column to store the image IDs.
    df.insert(0, "SubjectID", subjectids) #This line inserts another column to store the subject IDs.
    df.to_csv(f"{name}_embedding.csv", index = False) #This line writes the original DataFrame that is saved in the CSV file and removes the row labels.
    binary = (embeddings >= 0).astype(np.uint8) #This line uses the binarization method like zero-thresholding technique to convert the embedding values into binary values/bits.
    binarydf = pd.DataFrame(binary, columns = [(i+1) for i in range(embeddings.shape[1])]) #This line creates another DataFrame to include the binary templates and column labels.
    binarydf.insert(0, "ImageID", imageids) #This line inserts a column to store the image IDs.
    binarydf.insert(0, "SubjectID", subjectids) #This line inserts a column to store the subject IDs.
    binarydf.to_csv(f"{name}_binary.csv", index = False) #This line writes the binary DataFrame that is saved in the CSV file and removes the row labels.

"""
The lines that are below this multi-line comment define the probe_csv_results() function that uses the probe set's condition to find the score matrix, display the histogram, and calculate and return the decidability index value.
"""
def probe_csv_results(probeset, imageid):
    #FIX4: The original matrix was (number of probes x number of probes) and the inner loop stopped at the number of probes, so the probes were
    #      only compared with ALL 994 gallery templates when nothing was missing. The columns now always cover every gallery template.
    probebits = probeset.iloc[:, 2:].to_numpy() #This line uses the binary values of the probe set's condition as a Numpy array.
    gallerybits = gallerybinaryreaddf.iloc[:, 2:].to_numpy() #This line uses the binary values of all gallery templates as a Numpy array.
    scorematrixprobe = np.zeros((probebits.shape[0], gallerybits.shape[0])) #This line creates a 2D matrix (probes x ALL gallery templates) with zeros.
    #FIX5: The original nested loop called .iloc for every single pair, which is very slow. Each probe is now XOR-ed with all gallery templates at once (same Hamming Distance values).
    for i in range(probebits.shape[0]):
        scorematrixprobe[i, :] = np.sum(gallerybits ^ probebits[i], axis = 1) #This line uses the Hamming Distance that has the XOR operator and finds the scores of probe i against every gallery template.

    probedf = pd.DataFrame(scorematrixprobe, index = [f"{sid}_{iid}" for sid, iid in zip(probeset["SubjectID"], probeset["ImageID"])], columns = [f"{sid}_{iid}" for sid, iid in zip(gallerybinaryreaddf["SubjectID"], gallerybinaryreaddf["ImageID"])]) #This line creates a DataFrame to include the scores and row and column labels.
    print(f"Original size of the Score Matrix Img{imageid}:", probedf.shape) #This line prints the original size of the score matrix.
    print(f"Total number of scores of the Score Matrix Img{imageid}:", probedf.size) #This line prints the total number of scores of the score matrix.
    probedf.to_csv(f"ScoreMatrixImg{imageid}.csv", index = True) #This line writes this score matrix that is saved in the CSV file and adds the row labels.

    #FIX4: The original code assumed the genuine scores are on the diagonal, which is only true when row i and column i are the same subject.
    #      Genuine and impostor scores are now separated by matching the subject IDs, the same way as for Score Matrix A.
    genuinemask = probeset["SubjectID"].to_numpy()[:, None] == gallerybinaryreaddf["SubjectID"].to_numpy()[None, :] #This line marks every cell where the probe and the gallery template have the same subject ID.
    genuinescores = scorematrixprobe[genuinemask] #This line finds the genuine scores (same subject) of the score matrix.
    impostorscores = scorematrixprobe[~genuinemask] #This line finds the imposter scores (different subjects) of the score matrix.
    decidabilityindex = ((np.sqrt(2) * np.abs(np.mean(genuinescores) - np.mean(impostorscores)))/(np.sqrt((np.std(genuinescores) ** 2) + (np.std(impostorscores) ** 2)))) #This line uses the decidability index value formula to calculate the decidability index value.
    print(f"The d' value of the Score Matrix Img{imageid} =", decidabilityindex, "\n") #This line prints the decidability index value and a new line.
    
    plt.figure(figsize = (8,5)) #This line increases the width and the height of the figure/image.
    plt.hist(genuinescores, bins = 50, density = True, alpha = 0.6, color = "blue", label = "Genuine scores") #This line plots the histogram of the genuine scores.
    plt.hist(impostorscores, bins = 50, density = True, alpha = 0.6, color = "red", label = "Impostor scores") #This line plots the histogram of the impostor scores.
    plt.xlabel("Scores") #This line provides the label of x-axis.
    plt.ylabel("Density") #This line provides the label of y-axis.
    plt.title(f"Score Distributions of the Score Matrix Img{imageid}") #This line provides the title of this figure for the score distributions.
    plt.legend() #This line includes a legend that identifies these score distributions.
    plt.grid(alpha = 0.3) #This line adds visible grid lines to this figure with 30% transparency/visibility.
    plt.savefig(f"Histogram{imageid}.png") #This line saves this figure as the PNG file.
    plt.show() #This line displays this figure.
    return decidabilityindex #This line returns the decidability index value.

galleryset = Path(r"C:\Users\yadhu\Desktop\Biometrics_Project\EECS700_Biometrics_Group_Project\GallerySet") #Use a different path or the location of the Gallery Set in your device.
probeset = Path(r"C:\Users\yadhu\Desktop\Biometrics_Project\EECS700_Biometrics_Group_Project\ProbeSet") #Use a different path or the location of the Probe Set in your device.
#FIX1: The two dataset folders can now also be given on the command line: python Project.py <GallerySet folder> <ProbeSet folder>
if len(sys.argv) == 3:
    galleryset = Path(sys.argv[1]) #This line uses the Gallery Set folder given on the command line.
    probeset = Path(sys.argv[2]) #This line uses the Probe Set folder given on the command line.

galleryfiles = sorted(galleryset.rglob("*"), key = numerical_sort) #This line recursively retrieves the Gallery Set's images/files and numerically sorts them by the numerical_sort() function.
#FIX2: Accepts every extension in imageextensions instead of only ".jpg".
galleryimages = [{"path": g, "data": g.read_bytes()} for g in galleryfiles if g.is_file() and g.suffix.lower() in imageextensions] #This line finds the paths and data of the images of Gallery Set.
print("Total number of images of Gallery Set =", len(galleryimages)) #This line prints the total number of images of Gallery Set (should be 994).

probefiles = sorted(probeset.rglob("*"), key = numerical_sort) #This line recursively retrieves the Probe Set's images/files and numerically sorts them by the numerical_sort() function.
#FIX2: Accepts every extension in imageextensions instead of only ".jpg".
probeimages = [{"path": p, "data": p.read_bytes()} for p in probefiles if p.is_file() and p.suffix.lower() in imageextensions] #This line finds the paths and data of the images of Probe Set.
print("Total number of images of Probe Set =", len(probeimages)) #This line prints the total number of images of Probe Set (should be 3976).

#FIX10: Validate dataset completeness before feature extraction, so the script stops early instead of building matrices of the wrong size.
if len(galleryimages) != 994 or len(probeimages) != 3976:
    raise ValueError(
        f"Incomplete dataset: "
        f"Gallery={len(galleryimages)}/994, "
        f"Probe={len(probeimages)}/3976"
    ) #This line stops the program and prints how many images were found compared with how many are expected.

galleryimagedata = [np.array(Image.open(image["path"])) for image in galleryimages] #This line opens the images of Gallery Set, converts these images into Numpy arrays, and stores their data.
probeimagedata = [np.array(Image.open(image["path"])) for image in probeimages] #This line opens the images of Probe Set, converts these images into Numpy arrays, and stores their data.

print("Gallery Set's Images' size:", {g.shape for g in galleryimagedata}) #This line prints the size of the images of Gallery Set. 
print("Probe Set's Images' size:", {p.shape for p in probeimagedata}, "\n") #This line prints the size of the images of Probe Set and a new line.

#FIX12: Only the face detector and the ArcFace recognition model are loaded. The default package also runs age/gender and two extra landmark models
#       on every face, which this project never uses. Skipping them makes extraction much faster and does not change the embeddings.
model = FaceAnalysis(name = "buffalo_l", providers = ["CPUExecutionProvider"], allowed_modules = ["detection", "recognition"]) #This line uses and loads the pre-trained deep learning model's package (detection + recognition only).
model.prepare(ctx_id = -1) #This line prepares and runs the model on CPU.
print("Pre-trained model ArcFace-ResNet50 is loaded successfully.") #This line prints the message if the model is downloaded and used successfully.
warnings.filterwarnings("ignore", category = FutureWarning, module = "insightface.utils.face_align") #This line ignores and suppresses the warnings of the model.

starttime = time.time() #This line records the start time of the embedding of the images of Gallery and Probe Sets. 
#FIX3: extraction_embeddings() now returns ALL image paths plus the detected and fallback lists, so every image keeps its template.
galleryembeddings, galleryall, gallerydetected, galleryfallback = (extraction_embeddings(galleryimages, model, "Gallery Set images")) #This line uses the extraction_embeddings() function to extract the facial features of the images of Gallery Set.
probeembeddings, probeall, probedetected, probefallback = (extraction_embeddings(probeimages, model, "Probe Set images")) #This line uses the extraction_embeddings() function to extract the facial features of the images of Probe Set.
endtime = time.time() #This line records the end time of the embedding of the images of Gallery and Probe Sets.

print("Gallery Set's Images' embeddings' size:", galleryembeddings.shape) #This line prints the embeddings' size of the images of Gallery Set.
print("Gallery Set's Images' detected faces' count and percentage =", len(gallerydetected), "or " + str((len(gallerydetected)/len(galleryall)) * 100) + "%") #This line prints the count and percentage of the Gallery Set's images whose faces were detected.
print("Gallery Set's Images' whole-image fallback count and percentage =", len(galleryfallback), "or " + str((len(galleryfallback)/len(galleryall)) * 100) + "%") #FIX3: This line prints the count and percentage of the Gallery Set's images that used the whole-image fallback (no image is dropped).
print("Probe Set's Images' embeddings' size:", probeembeddings.shape) #This line prints the embeddings' size of the images of Probe Set.
print("Probe Set's Images' detected faces' count and percentage =", len(probedetected), "or " + str((len(probedetected)/len(probeall)) * 100) + "%") #This line prints the count and percentage of the Probe Set's images whose faces were detected.
print("Probe Set's Images' whole-image fallback count and percentage =", len(probefallback), "or " + str((len(probefallback)/len(probeall)) * 100) + "%") #FIX3: This line prints the count and percentage of the Probe Set's images that used the whole-image fallback (no image is dropped).
print("Total Image Embedding runtime =", (endtime - starttime), "sec or", ((endtime - starttime)/60), "min\n") #This line prints the total execution time of the Image embedding vectors and a new line.

gallerysubjectids, galleryimageids = extraction_ids(galleryall) #FIX3: This line uses the extraction_ids() function to extract the subject and image IDs of ALL images of Gallery Set.
probesubjectids, probeimageids = extraction_ids(probeall) #FIX3: This line uses the extraction_ids() function to extract the subject and image IDs of ALL images of Probe Set.

binary_csv_results(galleryembeddings, gallerysubjectids, galleryimageids, "GallerySet") #This line uses the binary_csv_results() function to create the binary templates of Gallery Set.
binary_csv_results(probeembeddings, probesubjectids, probeimageids, "ProbeSet") #This line uses the binary_csv_results() function to create the binary templates of Probe Set.

galleryreaddf = pd.read_csv("GallerySet_embedding.csv") #This line reads and stores the GallerySet_embedding.csv file in a separate DataFrame.
probereaddf = pd.read_csv("ProbeSet_embedding.csv") #This line reads and stores the ProbeSet_embedding.csv file in a separate DataFrame.
gallerybinaryreaddf = pd.read_csv("GallerySet_binary.csv") #This line reads and stores the GallerySet_binary.csv file in a separate DataFrame.
probebinaryreaddf = pd.read_csv("ProbeSet_binary.csv") #This line reads and stores the ProbeSet_binary.csv file in a separate DataFrame.

print("Gallery Set's Embeddings' template size:", galleryreaddf.shape) #This line prints the template size of the original embeddings of Gallery Set.
print("Probe Set's Embeddings' template size:", probereaddf.shape) #This line prints the template size of the original embeddings of Probe Set.
print("Gallery Set's Binary Embeddings' template size:", gallerybinaryreaddf.shape) #This line prints the template size of the binary embeddings of Gallery Set.
print("Probe Set's Binary Embeddings' template size:", probebinaryreaddf.shape) #This line prints the template size of the binary embeddings of Probe Set.

scorematrixA = np.zeros((probebinaryreaddf.shape[0], gallerybinaryreaddf.shape[0])) #This line creates the score matrix A or a 2D matrix of the given shape with zeros.

starttime2 = time.time() #This line records the start time of the calculation of the score matrix.
#FIX5: The original nested loop called .iloc about 3.95 million times, which is very slow. Each probe is now XOR-ed with all gallery templates at once (same Hamming Distance values).
probebitsA = probebinaryreaddf.iloc[:, 2:].to_numpy() #This line uses the binary values of the probe set as a Numpy array.
gallerybitsA = gallerybinaryreaddf.iloc[:, 2:].to_numpy() #This line uses the binary values of the gallery set as a Numpy array.
for i in range(probebitsA.shape[0]):
    scorematrixA[i, :] = np.sum(gallerybitsA ^ probebitsA[i], axis = 1) #This line uses the Hamming Distance that has the XOR operator and stores the scores of probe i against every gallery template.

Adf = pd.DataFrame(scorematrixA, index = [f"{sid}_{iid}" for sid, iid in zip(probesubjectids, probeimageids)], columns = [f"{sid}_{iid}" for sid, iid in zip(gallerysubjectids, galleryimageids)]) #This line creates a DataFrame to include the score matrix and row and column labels.
print("Original size of the Score Matrix A:", Adf.shape) #This line prints the original size of the score matrix A.
print("Total number of scores of the Score Matrix A:", Adf.size) #This line prints the total number of scores of the score matrix A.
Adf.to_csv("ScoreMatrixA.csv", index = True) #This line writes this score matrix that is saved in the ScoreMatrixA.csv file and adds the row labels.
endtime2 = time.time() #FIX8: Comment corrected (it said "start time"). This line records the end time of the calculation of the score matrix.
print("Total Hamming Distance runtime =", (endtime2 - starttime2), "sec or", ((endtime2 - starttime2)/60), "min\n") #This line prints the total execution time of the Score Matrix A and a new line.

starttime3 = time.time() #This line records the start time of the calculation of the genuine and impostor scores of the score matrix A.
#FIX6: The original nested loop called .iloc for all 3.95 million cells, which is very slow. The same subject-ID comparison is now done with one True/False mask.
#      The genuine and impostor scores (and their order) are exactly the same as before. The mask is also reused by the corrected CMC curve (FIX7).
probesubjectarray = np.array([probe_image.split("_")[0] for probe_image in Adf.index]) #This line splits the strings/names of the probe images at the underscore and finds the subject IDs of the probe images.
gallerysubjectarray = np.array([gallery_image.split("_")[0] for gallery_image in Adf.columns]) #This line splits the strings/names of the gallery images at the underscore and finds the subject IDs of the gallery images.
genuinemaskA = probesubjectarray[:, None] == gallerysubjectarray[None, :] #This line marks every cell where the probe image and the gallery image have the same subject ID.
genuinescoresA = scorematrixA[genuinemaskA] #This line finds the genuine scores (same subject IDs) of the score matrix A.
impostorscoresA = scorematrixA[~genuinemaskA] #This line finds the impostor scores (different subject IDs) of the score matrix A.
print("Number of genuine scores of the Score Matrix A =", len(genuinescoresA)) #This line prints the number of genuine scores of the score matrix A.
print("Number of impostor scores of the Score Matrix A =", len(impostorscoresA)) #This line prints the number of impostor scores of the score matrix A.

plt.figure(figsize = (8,5)) #This line increases the width and the height of the figure/image.
plt.hist(genuinescoresA, bins = 50, density = True, alpha = 0.6, color = "blue", label = "Genuine scores") #This line plots the histogram of the genuine scores of the score matrix A.
plt.hist(impostorscoresA, bins = 50, density = True, alpha = 0.6, color = "red", label = "Impostor scores") #This line plots the histogram of the impostor scores of the score matrix A.
plt.xlabel("Scores") #This line provides the label of x-axis.
plt.ylabel("Density") #This line provides the label of y-axis.
plt.title("Score Distributions of the Score Matrix A") #This line provides the title of this figure for the score distributions of the score matrix A.
plt.legend() #This line includes a legend that identifies these score distributions.
plt.grid(alpha = 0.3) #This line adds visible grid lines to this figure with 30% transparency/visibility.
plt.savefig("Histogram.png") #This line saves this figure as Histogram.png file.
plt.show() #This line displays this figure.

print("Mean of genuine scores of the Score Matrix A =", np.mean(genuinescoresA)) #This line prints the mean of genuine scores of the score matrix A.
print("Mean of impostor scores of the Score Matrix A =", np.mean(impostorscoresA)) #This line prints the mean of impostor scores of the score matrix A.
print("Standard deviation of genuine scores of the Score Matrix A =", np.std(genuinescoresA)) #This line prints the standard deviation of genuine scores of the score matrix A.
print("Standard deviation of impostor scores of the Score Matrix A =", np.std(impostorscoresA)) #This line prints the standard deviation of impostor scores of the score matrix A.
decidabilityindexA = ((np.sqrt(2) * np.abs(np.mean(genuinescoresA) - np.mean(impostorscoresA)))/(np.sqrt((np.std(genuinescoresA) ** 2) + (np.std(impostorscoresA) ** 2)))) #This line uses the decidability index value formula to calculate the decidability index value of the score matrix A.
print("The d' value of the Score Matrix A =", decidabilityindexA) #This line prints the decidability index value of the score matrix A.
endtime3 = time.time() #This line records the end time of the calculation of the genuine and impostor scores of the score matrix A.
print("Total System Performance runtime =", (endtime3 - starttime3), "sec or", ((endtime3 - starttime3)/60), "min\n") #This line prints the total execution time of the genuine and impostor scores and a new line.

starttime4 = time.time() #This line records the start time of the CMC curve of the score matrix A.
matrixA = np.array(Adf) #This line converts this score matrix into a Numpy array.
#FIX7: The original CMC checked whether the genuine score VALUE (genuinescoresA[i]) appeared among the t smallest scores. That has two problems:
#      (a) an impostor with the same Hamming Distance as the genuine match counted as a hit, so ties were counted in the probe's favor;
#      (b) genuinescoresA[i] is only probe i's genuine score if every probe has exactly one gallery match in order, otherwise it is misaligned.
#      Now each probe's genuine score is looked up by subject ID, and its rank = 1 + (number of impostors with a strictly smaller distance)
#      + (number of impostors with the SAME distance), i.e. ties are counted against the probe (the conservative choice).
genuineperprobeA = np.where(genuinemaskA, matrixA, np.inf).min(axis = 1) #This line finds each probe's genuine score in the column(s) with the same subject ID.
ranksperprobeA = np.sum(matrixA < genuineperprobeA[:, None], axis = 1) + np.sum(matrixA == genuineperprobeA[:, None], axis = 1) #This line finds the rank of each probe's correct gallery match (ties counted against the probe).
ratesA = [] #This line creates an empty list for the identification rates.

#The for-loop with 3 lines uses these ranks to calculate their corresponding Rank-t Identification Rates of the right matches for the probes.
for t in range(1, matrixA.shape[1] + 1):
    identificationrate = np.mean(ranksperprobeA <= t) * 100 #This line calculates the Rank-t Identification Rate as the percentage of probes whose correct match is within the top t gallery templates.
    ratesA.append(identificationrate) #This line appends or includes these identification rates of these ranks in the ratesA variable.
ratesA = np.array(ratesA) #This line converts the list of identification rates into a Numpy array.
ranksA = np.arange(1, matrixA.shape[1] + 1) #This line creates the Numpy array that contains the ranks.

maxrate = np.max(ratesA) #This line finds the maximum identification rate.
maxrank = np.where(ratesA == maxrate)[0][0] + 1 #This line finds the maximum identification rate's lowest rank.

print(f"Lowest rank of the Score Matrix A: Rank-{np.min(ranksA)}. Its Identification Rate = " + str(ratesA[0]) + "%") #This line prints the lowest rank of the score matrix A and its identification rate.
print(f"Highest rank of the Score Matrix A: Rank-{np.max(ranksA)}. Its Identification Rate = " + str(ratesA[-1]) + "%") #This line prints the highest rank of the score matrix A and its identification rate.
print("Lowest rank with the maximum identification rate: Rank-" + str(maxrank) + ". Its Identification Rate = " + str(maxrate) + "%") #This line prints the lowest rank and its maximum identification rate.

plt.figure(figsize = (8,5)) #This line increases the width and the height of the figure/image.
plt.plot(range(1, matrixA.shape[1] + 1), ratesA, color = "blue") #This line plots the CMC curve by using the Ranks and their Rank-t Identification Rates of the score matrix A.
plt.xlim(0, 1100) #This line sets the range of x-axis from 0 to 1100.
plt.xlabel("Rank (t)") #This line provides the label of x-axis.
plt.ylabel("Rank-t Identification Rate (%)") #This line provides the label of y-axis.
plt.title("Cumulative Match Characteristic (CMC) curve of the Score Matrix A") #This line provides the title of this figure for the Cumulative Match Characteristic (CMC) curve of the score matrix A.
plt.grid() #This line adds visible grid lines to this figure.
plt.savefig("CumulativeMatchCharacteristicCurve.png") #This line saves this figure as CumulativeMatchCharacteristicCurve.png file.
plt.show() #This line displays this figure.
endtime4 = time.time() #This line records the end time of the CMC curve of the score matrix A.
print("Total CMC Curve runtime =", (endtime4 - starttime4), "sec or", ((endtime4 - starttime4)/60), "min\n") #This line prints the total execution time of the CMC curve and a new line.

starttime5 = time.time() #This line records the start time of the ROC curve of the score matrix A.
concatscoresA = np.concatenate((genuinescoresA, impostorscoresA)) #This line concatenates the genuine and impostor scores of the score matrix A.
thresholdsA = np.sort(np.unique(concatscoresA)) #This line removes any duplicate scores and sorts these scores as the thresholds in an ascending order.
FARA = [] #This line creates an empty list for the False Accept Rates.
FRRA = [] #This line creates an empty list for the False Reject Rates.

#The for-loop with 5 lines uses these thresholds to determine the False Accept Rates and the False Reject Rates.
for t in thresholdsA:
    FAR = np.divide(np.sum(impostorscoresA <= t), len(impostorscoresA)) #This line uses the formula of False Accept Rates to calculate the proportions of the falsely accepted impostor scores.
    FRR = np.divide(np.sum(genuinescoresA > t), len(genuinescoresA)) #This line uses the formula of False Reject Rates to calculate the proportions of the falsely rejected genuine scores.
    FARA.append(FAR) #This line appends or includes the False Accept Rates of the score matrix A in the FARA variable.
    FRRA.append(FRR) #This line appends or includes the False Reject Rates of the score matrix A in the FRRA variable.
FARA = np.array(FARA) #This line converts the list of False Accept Rates into a Numpy array.
FRRA = np.array(FRRA) #This line converts the list of False Reject Rates into a Numpy array.
EERindex = np.argmin(np.abs(FARA - FRRA)) #This line finds the absolute differences of False Reject Rates and False Accept Rates and the index of the lowest difference.
EER = np.mean([FARA[EERindex], FRRA[EERindex]]) #This line finds the average of the minimum index's False Reject Rate and False Accept Rate of the score matrix A.
print("False Accept Rate (FAR) of the Score Matrix A =", round(FARA[EERindex], 2)) #This line prints the minimum index's False Accept Rate of the score matrix A.
print("False Reject Rate (FRR) of the Score Matrix A =", round(FRRA[EERindex], 2)) #This line prints the minimum index's False Reject Rate of the score matrix A.
print("Equal Error Rate (EER) of the Score Matrix A =", round(EER, 2)) #This line prints the Equal Error Rate of the score matrix A.
print("Threshold =", thresholdsA[EERindex]) #This line prints the threshold of the Equal Error Rate of the score matrix A.

plt.figure(figsize = (8,5)) #This line increases the width and the height of the figure/image.
plt.plot(FARA, FRRA, label = "ROC Curve")
plt.xlabel("False Accept Rate (FAR)") #This line provides the label of x-axis.
plt.ylabel("False Reject Rate (FRR)") #This line provides the label of y-axis.
plt.title("Receiver Operating Characteristic (ROC) curve of the Score Matrix A") #This line provides the title of this figure for the Receiver Operating Characteristic (ROC) curve of the score matrix A.
plt.scatter(FARA[EERindex], FRRA[EERindex], color = "black", label = "EER (FAR = FRR)", s = 15, zorder = 10) #This line adds a black scatter point at the Equal Error Rate of the ROC curve of the score matrix A.
plt.annotate(f"({round(FARA[EERindex], 2)}, {round(FRRA[EERindex], 2)})", xy = (FARA[EERindex], FRRA[EERindex]), xytext = (5, 5), textcoords = "offset points", fontsize = 8, color = "black", horizontalalignment = "left", verticalalignment = "center") #This line displays the coordinates of the black scatter point of the Equal Error Rate of the ROC curve of the score matrix A.
plt.legend() #This line includes a legend that identifies the ROC curve and the Equal Error Rate of the score matrix A.
plt.grid() #This line adds visible grid lines to this figure.
plt.savefig("ReceiverOperatingCharacteristicCurve.png") #This line saves this figure as ReceiverOperatingCharacteristicCurve.png file.
plt.show() #This line displays this figure.

plt.figure(figsize = (8,5)) #This line increases the width and the height of the figure/image.
plt.plot(thresholdsA, FARA, color = "blue", label = "FAR curve") #This line plots the Error Rate curve of the False Accept Rates of the score matrix A.
plt.plot(thresholdsA, FRRA, color = "red", label = "FRR curve") #This line plots the Error Rate curve of the False Reject Rates of the score matrix A.
plt.xlabel("Threshold") #This line provides the label of x-axis.
plt.ylabel("Error Rate") #This line provides the label of y-axis.
plt.title("Error Rate curves of the Score Matrix A") #This line provides the title of this figure for the Error Rate curves of the score matrix A.
plt.axvline(x = thresholdsA[EERindex], linestyle = "--", color = "black", label = "Threshold") #This line adds a black vertical line to locate the corresponding threshold of the Equal Error Rate.
plt.scatter(thresholdsA[EERindex], EER, color = "green", label = "EER (FAR = FRR)", zorder = 10) #This line adds a green scatter point at the intersection of the Error Rate curves of the score matrix A.
plt.annotate(f"({round(thresholdsA[EERindex], 5)}, {round(EER, 5)})", xy = (thresholdsA[EERindex], EER), xytext = (5, 5), textcoords = "offset points", fontsize = 8, color = "black") #This line displays the rounded coordinates of the green scatter point of the Equal Error Rate of the Error Rate curves of the score matrix A.
plt.legend(loc = "upper left") #This line includes a legend that identifies the Error Rate curves, the threshold, and the green scatter point of the score matrix A.
plt.grid() #This line adds visible grid lines to this figure.
plt.savefig("ErrorRateCurves.png") #This line saves this figure/image as ErrorRateCurves.png file.
plt.show() #This line displays this figure.
endtime5 = time.time() #This line records the end time of the ROC curve of the score matrix A.
print("Total ROC Curve runtime =", (endtime5 - starttime5), "sec or", ((endtime5 - starttime5)/60), "min\n") #This line prints the total execution time of the ROC curve and a new line.

starttime6 = time.time() #This line records the start time of the Probe Conditions.
noisyprobe = probebinaryreaddf[probebinaryreaddf["ImageID"] == "img2"] #This line creates a new DataFrame for img2 files or noisy probe images.
profileprobe = probebinaryreaddf[probebinaryreaddf["ImageID"] == "img3"] #This line creates a new DataFrame for img3 files or profile probe images.
blurryprobe = probebinaryreaddf[probebinaryreaddf["ImageID"] == "img4"] #This line creates a new DataFrame for img4 files or blurry probe images.
occludedprobe = probebinaryreaddf[probebinaryreaddf["ImageID"] == "img5"] #This line creates a new DataFrame for img5 files or occluded probe images.

print("Probe Set's noisy images' template size:", noisyprobe.shape) #This line prints the template size of the noisy images of Probe Set.
dnoisy = probe_csv_results(noisyprobe, 2) #This line uses the probe_csv_results() function to store the noisy images' score matrix, histogram, and decidability index value.
print("Probe Set's profile images' template size:",profileprobe.shape) #This line prints the template size of the profile images of Probe Set.
dprofile = probe_csv_results(profileprobe, 3) #This line uses the probe_csv_results() function to store the profile images' score matrix, histogram, and decidability index value.
print("Probe Set's blurry images' template size:", blurryprobe.shape) #This line prints the template size of the blurry images of Probe Set.
dblurry = probe_csv_results(blurryprobe, 4) #This line uses the probe_csv_results() function to store the blurry images' score matrix, histogram, and decidability index value.
print("Probe Set's occluded images' template size:",occludedprobe.shape) #This line prints the template size of the occluded images of Probe Set.
doccluded = probe_csv_results(occludedprobe, 5) #This line uses the probe_csv_results() function to store the occluded images' score matrix, histogram, and decidability index value.
decidabilityindexarray = [dnoisy, dprofile, dblurry, doccluded] #This line stores the decidability index values of these 4 Probe Conditions in a list.
print("Lowest d' value:", min(decidabilityindexarray)) #This line finds the lowest decidability index value of this list.
endtime6 = time.time() #This line records the end time of the Probe Conditions.
print("Total Probe Condition runtime =", (endtime6 - starttime6), "sec or", ((endtime6 - starttime6)/60), "min") #This line prints the total execution time of the Probe Conditions.