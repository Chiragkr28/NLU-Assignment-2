import os #checking if file is really there
import matplotlib.pyplot as plt #drawing the canvas
from wordcloud import WordCloud #the actual magic word cloud tool

def readSavedCorpusFileFromHardDriveAndDrawTheWordCloud(corpusFileNameString):
    #first we make sure the spider actually saved the file earlier
    if not os.path.exists(corpusFileNameString):
        print(f"Error: Could not find {corpusFileNameString}. please make sure it is in the same folder!")
        return
        
    print(f"Reading the massive text file ({corpusFileNameString}) now to draw the picture...")
    openedFileObject = open(corpusFileNameString, 'r', encoding='utf-8')
    massiveStringOfEverything = openedFileObject.read() #just reading the whole thing as one giant string
    openedFileObject.close()
    
    print("Drawing the word cloud. A popup window should appear!")
    #setting up the drawing tool with a white background so it looks professional for the report
    drawingToolInstance = WordCloud(width=800, height=400, background_color='white').generate(massiveStringOfEverything) 
    
    plt.figure(figsize=(10, 5))#setting canvas size
    plt.imshow(drawingToolInstance, interpolation='bilinear')
    plt.axis("off") # turning off the ugly borders
    plt.title("Task 1: Word Cloud of Deep Crawled English IITJ Corpus")
    plt.show()#pop it up on screen

if __name__ == "__main__":
    #running the quick tool
    readSavedCorpusFileFromHardDriveAndDrawTheWordCloud("cleaned_corpus_file.txt")