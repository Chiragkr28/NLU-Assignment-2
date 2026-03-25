import os#we need this to check file sizes in megabytes on the hard drive
import torch #we import pytorch becuse we need it for the math and gradients part
import torch.nn as nn
import torch.nn.functional as mathFunctions#we need this for cosine similarity math later
import torch.optim as optim#importing optimizers to update weights later in the loop
import urllib.request # this line does the fetching of web pages from the internet
from urllib.parse import urljoin, urlparse#so we need this to fix broken or half links we find on the pages
from bs4 import BeautifulSoup#so we use soup to clean the messy html tags
import re # regular expressions for nuking hindi and dots
import random#we need this for the negative sampling part to pick random words
import nltk#this is toolkit for basic words
from nltk.corpus import stopwords#this helps us remove useless words like 'the' and 'in'
import matplotlib.pyplot as plt #so we need this to draw graphs and plots
from wordcloud import WordCloud#this draws the big word picture
from sklearn.decomposition import PCA #this squashes our big math vectors down to a 2d graph
import numpy as np#just basic math arrays
from collections import Counter#so this helps us easily count which words appear the most times for the p1 report

# so we download stop words and punkt quietly just in case they are missing
nltk.download('punkt', quiet=True) 
nltk.download('punkt_tab', quiet=True) 
nltk.download('stopwords', quiet=True)

def createAndReturnACompletelyEmptyListForStorage():
    #so we are doing this to setup a blank list becuse we will need to store things later
    return []#returning it fresh

def downloadTheRawHypertextMarkupLanguageFromGivenLink(targetWebsiteUniformResourceLocatorString):
    websiteServerResponseObject = urllib.request.urlopen(targetWebsiteUniformResourceLocatorString, timeout=10) #added timeout so dead pages dont freeze us forever
    rawBytesDownloadedFromInternet = websiteServerResponseObject.read()#this line reads the actual bytes that we recieve from server
    return rawBytesDownloadedFromInternet.decode('utf-8', errors='ignore')#ignoring weird symbols so it dont crash

def stripAwayAllHtmlTagsAndKeepOnlyText(rawDownloadedHtmlStringData):
    # so we are doing this becuse html tags like divs will confuse our word moed completely
    parsedBeautifulSoupInstance = BeautifulSoup(rawDownloadedHtmlStringData, 'html.parser')#this sets up the parser
    extractedPureTextContent = parsedBeautifulSoupInstance.get_text(separator=' ') # getting text and putting space between them so words dont stick together
    return extractedPureTextContent#returning clean text

def extractAllNestedHyperlinksFromCurrentWebPage(rawDownloadedHtmlStringData, baseWebsiteUrlString):
    parsedBeautifulSoupInstance = BeautifulSoup(rawDownloadedHtmlStringData, 'html.parser')
    allAnchorTagsFoundList = parsedBeautifulSoupInstance.find_all('a', href=True)#we handleing the deep crawling here by finding all href tags
    extractedValidUrlsList = createAndReturnACompletelyEmptyListForStorage()
    
    for singleAnchorTag in allAnchorTagsFoundList:
        rawHrefLinkString = singleAnchorTag['href']
        fullyConstructedUrlString = urljoin(baseWebsiteUrlString, rawHrefLinkString) #glueing relative links like /academics to the base url so they actually work
        extractedValidUrlsList.append(fullyConstructedUrlString)
        
    return extractedValidUrlsList#sending back all the links we found inside this page

def verifyIfDiscoveredUrlIsSafeToCrawlAndBelongsToUniversity(targetUrlStringToCheck):
    parsedUrlObjectData = urlparse(targetUrlStringToCheck)
    if "iitj.ac.in" not in parsedUrlObjectData.netloc:
        return False#we check if it is an iitj link becuse we dont want to crawl google or youtube
        
    #if the link has /hi/ it means hindi so we drop it immediately to save time and keep corpus english
    if "/hi/" in targetUrlStringToCheck.lower():
        return False
        
    if targetUrlStringToCheck.lower().endswith(('.pdf', '.jpg', '.png', '.mp4', '.zip', '.doc', '.docx')):
        return False#pdf and jpg files will crash our text scraper so we drop them immediately
    return True #it passed the tests so it is safe to scrape

def convertAllExtractedCharactersToLowercase(mixedCaseStringInput):
    return mixedCaseStringInput.lower()#we need everything in small letters otherwise Exam and exam become two different words in the vectors

def annihilateAnythingThatIsNotStandardEnglishLetters(dirtyTextString):
    #so we did this becuse we only want english text and hindi fonts ruined it earlier
    strictEnglishOnlyRegexPattern = r'[^a-zA-Z\s]'#this regex only allows a to z and spaces
    textWithOnlyLettersAndSpaces = re.sub(strictEnglishOnlyRegexPattern, ' ', dirtyTextString)
    return textWithOnlyLettersAndSpaces # passing it back clean

def breakDownLargeTextStringIntoSeparateWordPieces(largeCleanedString):
    return nltk.word_tokenize(largeCleanedString)# we use nltk word tokenize instead of split becuse it handles english rules better

def filterOutUselessStopWordsFromOurTokenList(listOfDirtyWordTokens):
    englishStopWordsSetStorage = set(stopwords.words('english'))#grabbing standard list
    cleanedTokensWithoutStopWords = []#fresh list
    for singleWordPiece in listOfDirtyWordTokens:
        #so we do this becuse words like "is" and "the" ruin the nearest neighbor math later
        if singleWordPiece not in englishStopWordsSetStorage and len(singleWordPiece) > 2:#dropping short garbage words too
            cleanedTokensWithoutStopWords.append(singleWordPiece)
    return cleanedTokensWithoutStopWords#sending back clean words

# this is our main pipeline function that runs one document through all the cleaning steps above
def processSingleWebPageContentThroughFullCleaningPipeline(rawHypertextDocument):
    stepOneCleanText = stripAwayAllHtmlTagsAndKeepOnlyText(rawHypertextDocument)#first we strip the code tags
    stepTwoEnglishOnlyText = annihilateAnythingThatIsNotStandardEnglishLetters(stepOneCleanText)#killing hindi here
    stepThreeLowercasedText = convertAllExtractedCharactersToLowercase(stepTwoEnglishOnlyText) #then we make it lower
    stepFourTokenizedWordsList = breakDownLargeTextStringIntoSeparateWordPieces(stepThreeLowercasedText) #chopping it
    finalStepCleanTokensList = filterOutUselessStopWordsFromOurTokenList(stepFourTokenizedWordsList)#removing stop words to improve results
    return finalStepCleanTokensList

def executeDeepRecursiveBreadthFirstSearchCrawlingForDataset(seedInstituteWebsiteLinksList, maximumPagesToScrapeLimit):
    masterCollectionOfAllTokenizedDocuments = createAndReturnACompletelyEmptyListForStorage()
    urlsQueueToProcessList = list(seedInstituteWebsiteLinksList)#copying the seed links into our waiting line
    alreadyVisitedUrlsMemorySet = set()#keeping track so we dont visit the exact same page twice and get stuck in a loop
    
    pagesSuccessfullyScrapedCounter = 0
    
    #this is the main spider loop that runs until we hit our limit or run out of links
    while len(urlsQueueToProcessList) > 0 and pagesSuccessfullyScrapedCounter < maximumPagesToScrapeLimit:
        currentUrlBeingProcessedString = urlsQueueToProcessList.pop(0)#grabbing the next link in line
        cleanedUrlForMemoryCheck = currentUrlBeingProcessedString.split('#')[0] #cutting off weird url anchors
        
        if cleanedUrlForMemoryCheck in alreadyVisitedUrlsMemorySet:
            continue #we already did this one so skip it
            
        if not verifyIfDiscoveredUrlIsSafeToCrawlAndBelongsToUniversity(cleanedUrlForMemoryCheck):
            continue#failed safety check
            
        alreadyVisitedUrlsMemorySet.add(cleanedUrlForMemoryCheck)#saving to memory
        
        try:
            rawWebsiteHtmlData = downloadTheRawHypertextMarkupLanguageFromGivenLink(cleanedUrlForMemoryCheck) 
            completelyProcessedWordList = processSingleWebPageContentThroughFullCleaningPipeline(rawWebsiteHtmlData) #extracting the text for our word moed
            
            if len(completelyProcessedWordList) > 50:#only saving pages that actually have decent text on them
                masterCollectionOfAllTokenizedDocuments.append(completelyProcessedWordList)
                pagesSuccessfullyScrapedCounter += 1
                print(f"[{pagesSuccessfullyScrapedCounter}/{maximumPagesToScrapeLimit}] scraped strictly english text from: {cleanedUrlForMemoryCheck}")
                
            newLinksDiscoveredOnThisPageList = extractAllNestedHyperlinksFromCurrentWebPage(rawWebsiteHtmlData, cleanedUrlForMemoryCheck)#now the spider part where we rip out all the links on this page
            for newlyFoundLink in newLinksDiscoveredOnThisPageList:
                if newlyFoundLink not in alreadyVisitedUrlsMemorySet:
                    urlsQueueToProcessList.append(newlyFoundLink)#adding them to the back of the waiting line
                    
        except Exception:
            pass #ignoring 404 errors or dead links so it doesnt crash the spider
            
    return masterCollectionOfAllTokenizedDocuments # returning the massive crawled corpus

def saveCleanedCorpusToTextFileAndCalculateSizeInMegabytes(masterCollectionOfAllTokenizedDocuments, outputFileNameString):
    fileWritingObjectInstance = open(outputFileNameString, 'w', encoding='utf-8')#opening file to write
    totalWordCounter = 0
    for singleDocumentOfWords in masterCollectionOfAllTokenizedDocuments:
        joinedSentenceString = " ".join(singleDocumentOfWords)#gluing words
        fileWritingObjectInstance.write(joinedSentenceString + "\n")#writing line by line
        totalWordCounter += len(singleDocumentOfWords)
    fileWritingObjectInstance.close()#closing file to save it
    
    calculatedSizeInBytesInteger = os.path.getsize(outputFileNameString)#asking operating system for size
    calculatedSizeInMegabytesFloat = calculatedSizeInBytesInteger / (1024 * 1024)#doing the math to convert to mb
    return calculatedSizeInMegabytesFloat, len(masterCollectionOfAllTokenizedDocuments), totalWordCounter#sending numbers back

def calculateAndPrintTopTenMostFrequentWords(masterCollectionOfAllTokenizedDocuments):
    #we handleing the top 10 list here for the p1 report exactly as asked
    massiveContinuousListOfAllWords = []
    for singleDocumentOfWords in masterCollectionOfAllTokenizedDocuments:
        massiveContinuousListOfAllWords.extend(singleDocumentOfWords)
        
    frequencyCounterToolInstance = Counter(massiveContinuousListOfAllWords)#counts words magically
    topTenMostCommonWordsTuplesList = frequencyCounterToolInstance.most_common(10)
    
    formattedOutputString = ""
    for wordItemString, frequencyCountInteger in topTenMostCommonWordsTuplesList:
        formattedOutputString += f"{wordItemString}, {frequencyCountInteger}, "
        
    return formattedOutputString.rstrip(', ')#ripping off the last comma so it looks neat

def extractAndFormatThreeHundredDimensionalVectorForPrinting(trainedPyTorchNetwork, targetWordString, wordToIdDict):
    #so we pull the massive 300 vector here for the p1 report
    if targetWordString not in wordToIdDict:
        return f"{targetWordString} - word not found in corpus"
        
    wordIdNumber = wordToIdDict[targetWordString]
    #we check which moed type it is becuse skipgram has targetwordsmatrix
    if hasattr(trainedPyTorchNetwork, 'internalEmbeddingMatrixLayer'):
        rawVectorDataArray = trainedPyTorchNetwork.internalEmbeddingMatrixLayer.weight[wordIdNumber].detach().numpy()
    else:
        rawVectorDataArray = trainedPyTorchNetwork.targetWordsMatrixLayer.weight[wordIdNumber].detach().numpy()
        
    commaSeparatedNumberString = ", ".join([f"{numValue:.4f}" for numValue in rawVectorDataArray])
    return f"{targetWordString} - {commaSeparatedNumberString}"

def drawVisualWordCloudUsingOurCleanedDataset(masterCollectionOfAllTokenizedDocuments):
    massiveStringOfEverything = "" #we glue everything into one massive string becuse wordcloud library expects a string not a list
    for singleDocumentOfWords in masterCollectionOfAllTokenizedDocuments:
        massiveStringOfEverything += " ".join(singleDocumentOfWords) + " "#sticking spaces between them
        
    drawingToolInstance = WordCloud(width=800, height=400, background_color='white').generate(massiveStringOfEverything) 
    plt.figure(figsize=(10, 5))#setting canvas size
    plt.imshow(drawingToolInstance, interpolation='bilinear')
    plt.axis("off") # turning off the borders
    plt.title("Task 1: Word Cloud of Deep Crawled English IITJ Corpus")
    plt.show()#pop it up on screen

def constructVocabularyDictionariesForPyTorchEmbeddingLayers(masterCollectionOfAllTokenizedDocuments):
    #pytorch cant read strings so we have to assign a math number to every unique word we found
    memorySetForUniqueWords = set()#we use set becuse it throws away duplicate words automatically
    for singleDocumentOfWords in masterCollectionOfAllTokenizedDocuments:#looping documents
        for individualWordItem in singleDocumentOfWords:
            memorySetForUniqueWords.add(individualWordItem) 
            
    dictionaryMappingWordToString = {} 
    dictionaryMappingStringToWord = {}
    
    for numberIndexCounter, uniqueWordString in enumerate(memorySetForUniqueWords):
        dictionaryMappingWordToString[uniqueWordString] = numberIndexCounter # linking string to number
        dictionaryMappingStringToWord[numberIndexCounter] = uniqueWordString
        
    return dictionaryMappingWordToString, dictionaryMappingStringToWord, len(memorySetForUniqueWords)

def generateTrainingDataPairsForContinuousBagOfWords(masterCollectionOfAllTokenizedDocuments, wordToNumberDict, windowSizeToSlide):
    trainingDataPairsListStorage = []# we handleing the context pairs for cbow here which means looking at words around a target word
    for singleDocumentOfWords in masterCollectionOfAllTokenizedDocuments:
        for targetIndexPosition in range(windowSizeToSlide, len(singleDocumentOfWords) - windowSizeToSlide):
            leftSideWords = singleDocumentOfWords[targetIndexPosition - windowSizeToSlide : targetIndexPosition]
            rightSideWords = singleDocumentOfWords[targetIndexPosition + 1 : targetIndexPosition + windowSizeToSlide + 1] 
            combinedContextWords = leftSideWords + rightSideWords
            
            contextNumbersList = [wordToNumberDict[word] for word in combinedContextWords]
            targetNumberId = wordToNumberDict[singleDocumentOfWords[targetIndexPosition]]
            trainingDataPairsListStorage.append((contextNumbersList, targetNumberId)) 
    return trainingDataPairsListStorage 

def generateTrainingDataForSkipGramWithNegativeSampling(masterCollectionOfAllTokenizedDocuments, wordToNumberDict, windowSizeToSlide, numberOfNegativeSamplesToPick, totalVocabSize):
    skipGramTrainingPairsWithLabels = []#so skipgram is flipped it takes one word and guesses context.
    
    for singleDocumentOfWords in masterCollectionOfAllTokenizedDocuments:
        for targetIndexPosition in range(windowSizeToSlide, len(singleDocumentOfWords) - windowSizeToSlide):
            targetNumberId = wordToNumberDict[singleDocumentOfWords[targetIndexPosition]]
            leftSideWords = singleDocumentOfWords[targetIndexPosition - windowSizeToSlide : targetIndexPosition]
            rightSideWords = singleDocumentOfWords[targetIndexPosition + 1 : targetIndexPosition + windowSizeToSlide + 1] 
            combinedContextWords = leftSideWords + rightSideWords
            
            for contextWordString in combinedContextWords:
                contextWordId = wordToNumberDict[contextWordString]
                skipGramTrainingPairsWithLabels.append((targetNumberId, contextWordId, 1.0))#these are the real context words so the label is 1
                
                for _ in range(numberOfNegativeSamplesToPick):#now we pick random fake words for negative sampling
                    randomFakeWordId = random.randint(0, totalVocabSize - 1)
                    skipGramTrainingPairsWithLabels.append((targetNumberId, randomFakeWordId, 0.0))#0 means fake pair
                    
    return skipGramTrainingPairsWithLabels

class CustomContinuousBagOfWordsPyTorchArchitecture(nn.Module):
    #so this is the cbow neural network class using pytorch module
    def __init__(self, sizeOfEntireVocabulary, sizeOfEmbeddingVectors):
        super(CustomContinuousBagOfWordsPyTorchArchitecture, self).__init__()
        self.internalEmbeddingMatrixLayer = nn.Embedding(sizeOfEntireVocabulary, sizeOfEmbeddingVectors) 
        self.linearOutputPredictionLayer = nn.Linear(sizeOfEmbeddingVectors, sizeOfEntireVocabulary)
        
    def forward(self, incomingContextNumbersTensor):
        extractedVectorsFromMatrix = self.internalEmbeddingMatrixLayer(incomingContextNumbersTensor)
        averagedContextVector = torch.mean(extractedVectorsFromMatrix, dim=1)
        rawPredictionScores = self.linearOutputPredictionLayer(averagedContextVector) 
        return rawPredictionScores
        
    def extractVectorForSpecificWord(self, wordIndexInteger):
        return self.internalEmbeddingMatrixLayer.weight[wordIndexInteger]

class CustomSkipGramWithNegativeSamplingPyTorchArchitecture(nn.Module):
    #this is the skipgram with negative sampling class
    def __init__(self, sizeOfEntireVocabulary, sizeOfEmbeddingVectors):
        super(CustomSkipGramWithNegativeSamplingPyTorchArchitecture, self).__init__()
        self.targetWordsMatrixLayer = nn.Embedding(sizeOfEntireVocabulary, sizeOfEmbeddingVectors)#we need two matrices for skipgram neg sampling.
        self.contextWordsMatrixLayer = nn.Embedding(sizeOfEntireVocabulary, sizeOfEmbeddingVectors)
        
    def forward(self, targetWordIndexTensor, contextWordIndexTensor):
        targetVector = self.targetWordsMatrixLayer(targetWordIndexTensor)
        contextVector = self.contextWordsMatrixLayer(contextWordIndexTensor)
        dotProductResult = torch.sum(targetVector * contextVector, dim=1)#dot product math pushes real pairs closer and fake pairs apart
        return dotProductResult
        
    def extractVectorForSpecificWord(self, wordIndexInteger):
        return self.targetWordsMatrixLayer.weight[wordIndexInteger]#usually in skipgram the target matrix becomes the final embeddings

def runTheManualTrainingLoopForOurCustomPyTorchMoed(customPyTorchNetwork, preparedTrainingDataPairs, amountOfEpochsToRun, learningRateFloatValue):
    lossCalculationFunction = nn.CrossEntropyLoss()
    stochasticGradientDescentOptimizer = optim.SGD(customPyTorchNetwork.parameters(), lr=learningRateFloatValue)
    finalLossToReport = 0
    chunkSizeForBatchingLimit = 512 #increased batch size becuse corpus is massive now
    
    for currentEpochNumber in range(amountOfEpochsToRun):
        totalLossForThisEntireEpoch = 0.0
        random.shuffle(preparedTrainingDataPairs)#mixing it up so it learns better
        
        #looping through the list taking big chunks so pytorch can do matrix math fast
        for sliceStartIndex in range(0, len(preparedTrainingDataPairs), chunkSizeForBatchingLimit):
            dataChunkList = preparedTrainingDataPairs[sliceStartIndex : sliceStartIndex + chunkSizeForBatchingLimit]
            
            contextNumbersListBatch = [item[0] for item in dataChunkList]#separating the chunks into lists
            targetNumberListBatch = [item[1] for item in dataChunkList]
            
            contextTensor = torch.tensor(contextNumbersListBatch, dtype=torch.long)#converting the whole batch into tensors at once
            targetTensor = torch.tensor(targetNumberListBatch, dtype=torch.long)
            
            customPyTorchNetwork.zero_grad() 
            predictionsOutput = customPyTorchNetwork(contextTensor)
            calculatedErrorAmount = lossCalculationFunction(predictionsOutput, targetTensor) 
            calculatedErrorAmount.backward()
            stochasticGradientDescentOptimizer.step() 
            totalLossForThisEntireEpoch += calculatedErrorAmount.item()
            
        finalLossToReport = totalLossForThisEntireEpoch
        
    return customPyTorchNetwork, finalLossToReport 

def runTrainingLoopForSkipGramNegativeSampling(sgnsPyTorchNetwork, sgnsTrainingPairs, amountOfEpochsToRun, learningRateFloatValue):
    binaryLossFunction = nn.BCEWithLogitsLoss()#we use binary cross entropy here becuse labels are just 1 or 0
    sgdOptimizerTool = optim.SGD(sgnsPyTorchNetwork.parameters(), lr=learningRateFloatValue)
    finalLossToReport = 0
    chunkSizeForBatchingLimit = 512#fixing the slow speed here too
    
    for currentEpochNumber in range(amountOfEpochsToRun):
        totalLossForEpochTracker = 0.0
        random.shuffle(sgnsTrainingPairs)
        
        for sliceStartIndex in range(0, len(sgnsTrainingPairs), chunkSizeForBatchingLimit):
            dataChunkList = sgnsTrainingPairs[sliceStartIndex : sliceStartIndex + chunkSizeForBatchingLimit]
            
            targetIdBatch = [item[0] for item in dataChunkList]
            contextIdBatch = [item[1] for item in dataChunkList]
            realOrFakeLabelBatch = [item[2] for item in dataChunkList]
            
            tTensor = torch.tensor(targetIdBatch, dtype=torch.long)
            cTensor = torch.tensor(contextIdBatch, dtype=torch.long)
            labelTensor = torch.tensor(realOrFakeLabelBatch, dtype=torch.float)
            
            sgnsPyTorchNetwork.zero_grad()
            dotProductScores = sgnsPyTorchNetwork(tTensor, cTensor)
            calculatedError = binaryLossFunction(dotProductScores, labelTensor)
            calculatedError.backward()
            sgdOptimizerTool.step()
            totalLossForEpochTracker += calculatedError.item()
            
        finalLossToReport = totalLossForEpochTracker
        
    return sgnsPyTorchNetwork, finalLossToReport

def performSemanticNearestNeighborMathEvaluation(trainedPyTorchNetwork, targetWordString, wordToIdDict, idToWordDict, amountToFind):
    if targetWordString not in wordToIdDict:
        return ["word missing from vocab"]
        
    targetWordIdNumber = wordToIdDict[targetWordString]
    targetWordVectorState = trainedPyTorchNetwork.extractVectorForSpecificWord(targetWordIdNumber).unsqueeze(0)
    
    if hasattr(trainedPyTorchNetwork, 'internalEmbeddingMatrixLayer'):
         allVocabularyVectorsMatrix = trainedPyTorchNetwork.internalEmbeddingMatrixLayer.weight
    else:
         allVocabularyVectorsMatrix = trainedPyTorchNetwork.targetWordsMatrixLayer.weight
    
    cosineSimilarityScoresArray = mathFunctions.cosine_similarity(targetWordVectorState, allVocabularyVectorsMatrix)
    topMatchingIndicesNumbers = torch.argsort(cosineSimilarityScoresArray, descending=True)[:amountToFind + 1]
    
    closestWordsFoundList = []
    for indexNum in topMatchingIndicesNumbers:
        numberAsInt = indexNum.item()
        if numberAsInt != targetWordIdNumber:
            closestWordsFoundList.append(idToWordDict[numberAsInt])
            
    return closestWordsFoundList[:amountToFind]

def tryToFindInterestingAnalogyMathematically(trainedPyTorchNetwork, wordA, wordB, wordC, wordToIdDict, idToWordDict):
    if wordA not in wordToIdDict or wordB not in wordToIdDict or wordC not in wordToIdDict:
        return f"{wordA}:{wordB} :: {wordC}: (missing words in small corpus)"
        
    vectorForA = trainedPyTorchNetwork.extractVectorForSpecificWord(wordToIdDict[wordA])
    vectorForB = trainedPyTorchNetwork.extractVectorForSpecificWord(wordToIdDict[wordB])
    vectorForC = trainedPyTorchNetwork.extractVectorForSpecificWord(wordToIdDict[wordC])
    
    calculatedResultVector = (vectorForB - vectorForA + vectorForC).unsqueeze(0)
    
    if hasattr(trainedPyTorchNetwork, 'internalEmbeddingMatrixLayer'):
         allVocabularyVectorsMatrix = trainedPyTorchNetwork.internalEmbeddingMatrixLayer.weight
    else:
         allVocabularyVectorsMatrix = trainedPyTorchNetwork.targetWordsMatrixLayer.weight
         
    cosineSimilarityScoresArray = mathFunctions.cosine_similarity(calculatedResultVector, allVocabularyVectorsMatrix)
    topMatchingIndex = torch.argmax(cosineSimilarityScoresArray).item()
    
    resultWordString = idToWordDict[topMatchingIndex]
    return f"{wordA}:{wordB} :: {wordC}:{resultWordString}"

def constructTwoDimensionalVisualMapUsingPrincipalComponentAnalysis(trainedNetworkOne, trainedNetworkTwo, listOfWordsToDraw, wordToIdDict, titleOne, titleTwo):
    validWordsWeActuallyFound = [w for w in listOfWordsToDraw if w in wordToIdDict]#we draw both cbow and skipgram on subplots so you can compare them side by side for task 4
    
    if len(validWordsWeActuallyFound) < 2:
        print("not enough words found to draw graph.")
        return
        
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
    dimensionSquashingTool = PCA(n_components=2)
    
    #plot 1 cbow
    vectorArraysOne = [trainedNetworkOne.extractVectorForSpecificWord(wordToIdDict[w]).detach().numpy() for w in validWordsWeActuallyFound]
    coordsOne = dimensionSquashingTool.fit_transform(np.array(vectorArraysOne))
    ax1.scatter(coordsOne[:, 0], coordsOne[:, 1], c='blue')
    for i, w in enumerate(validWordsWeActuallyFound):
        ax1.annotate(w, xy=(coordsOne[i, 0], coordsOne[i, 1]))
    ax1.set_title(titleOne)
    
    #plot 2 skipgram
    vectorArraysTwo = [trainedNetworkTwo.extractVectorForSpecificWord(wordToIdDict[w]).detach().numpy() for w in validWordsWeActuallyFound]
    coordsTwo = dimensionSquashingTool.fit_transform(np.array(vectorArraysTwo))
    ax2.scatter(coordsTwo[:, 0], coordsTwo[:, 1], c='red')
    for i, w in enumerate(validWordsWeActuallyFound):
        ax2.annotate(w, xy=(coordsTwo[i, 0], coordsTwo[i, 1]))
    ax2.set_title(titleTwo)
    
    plt.suptitle("Task 4: Visualization of Clusters (PCA)")
    plt.show()

#this function glues everything together and runs the execution
def executeTheCompleteDataProcessingAndTrainingPipeline():
    instituteSeedUrlsToStartCrawlingFromList = [
        "https://iitj.ac.in/", 
        "https://iitj.ac.in/academics/index.php",
        "https://iitj.ac.in/research/index.php",
        "https://iitj.ac.in/departments/index.php",
        "https://iitj.ac.in/office-of-academics/en/Academic-Regulations",
        "https://intranet.iitj.ac.in/acad_website/ug_curriculum/1ST%20YEAR%20Curriculum%20updated%2025.3.22.htm",
        "https://www.iitj.ac.in/main/en/recruitments",
        "https://www.iitj.ac.in/Bachelor-of-Technology/en/Bachelor-of-Technology",
        "https://www.iitj.ac.in/People/List?dept=computer-science-engineering&c=1c8346b0-07a4-401e-bce0-7f571bb4fabd",
        "https://www.iitj.ac.in/computer-science-engineering/en/doctoral-programs",
        "https://www.iitj.ac.in/computer-science-engineering/",
        "https://www.iitj.ac.in/People/List?dept=school-of-artificial-intelligence-data-science&c=ce26246f-00c9-4286-bb4c-7f023b4c5460",
        "https://www.iitj.ac.in/main/en/research-highlight",
        "https://www.iitj.ac.in/office-of-research-development/en/office-of-research-and-development",
        "https://www.iitj.ac.in/main/en/research-areas-removed",
        "https://www.iitj.ac.in/main/en/news"
    ]
    
    print("\n========== TASK 1: DATASET PREPARATION (DEEP SPIDER CRAWL) ==========")
    print("starting the spider crawl! ")
    maximumPagesForSpiderToCrawlBeforeStoppingLimit = 150 #i set the limit to 150 pages so you dont get banned. change it higher if you want to risk it.
    
    cleanedCorpusData = executeDeepRecursiveBreadthFirstSearchCrawlingForDataset(instituteSeedUrlsToStartCrawlingFromList, maximumPagesForSpiderToCrawlBeforeStoppingLimit)
    
    if len(cleanedCorpusData) == 0:
         print("error we got no data. spider failed.")
         return 
         
    corpusFileSizeMegabytes, totalDocs, totalTokens = saveCleanedCorpusToTextFileAndCalculateSizeInMegabytes(cleanedCorpusData, "cleaned_corpus_file.txt")
    wordToNumDict, numToWordDict, totalVocabSize = constructVocabularyDictionariesForPyTorchEmbeddingLayers(cleanedCorpusData)
    
    print(f"\nSize of corpus file")
    print(f"File size: {corpusFileSizeMegabytes:.6f} MB")
    
    print(f"\ntop-10 words (frequency-wise)")
    topTenWordsFormattedList = calculateAndPrintTopTenMostFrequentWords(cleanedCorpusData)
    print(topTenWordsFormattedList)
    
    print(f"\n[INFO] Total Docs: {totalDocs} | Total Tokens: {totalTokens} | Vocab Size: {totalVocabSize}")
    #drawVisualWordCloudUsingOurCleanedDataset(cleanedCorpusData) #uncomment if you want the word cloud again
    
    print("\n========== TASK 2: MODEL TRAINING (HYPERPARAMETER EXPERIMENTS) ==========")
    #we explicitly need 300 dimensions now for the p1 report question!
    experimentDimensionsList = [100, 300]
    experimentWindowSizesList = [3, 5]
    numberOfNegativeSamplesToUse = 5
    epochsToTrain = 30 
    
    bestCbowMoed = None
    bestSgnsMoed = None
    best300DimMoed = None #we save this one specifically for the p1 report question
    
    for dimSize in experimentDimensionsList:
        for winSize in experimentWindowSizesList:
            print(f"\n[Running Exp] Dim: {dimSize}, Window: {winSize}")
            
            #training cbow
            cbowPairs = generateTrainingDataPairsForContinuousBagOfWords(cleanedCorpusData, wordToNumDict, winSize)
            cbowNetwork = CustomContinuousBagOfWordsPyTorchArchitecture(totalVocabSize, dimSize)
            cbowTrained, cbowFinalLoss = runTheManualTrainingLoopForOurCustomPyTorchMoed(cbowNetwork, cbowPairs, epochsToTrain, 0.05)#bumped learning rate slightly
            print(f" -> CBOW Final Loss: {cbowFinalLoss:.2f}")
            
            #training skipgram with negative sampling
            sgnsPairs = generateTrainingDataForSkipGramWithNegativeSampling(cleanedCorpusData, wordToNumDict, winSize, numberOfNegativeSamplesToUse, totalVocabSize)
            sgnsNetwork = CustomSkipGramWithNegativeSamplingPyTorchArchitecture(totalVocabSize, dimSize)
            sgnsTrained, sgnsFinalLoss = runTrainingLoopForSkipGramNegativeSampling(sgnsNetwork, sgnsPairs, epochsToTrain, 0.05)
            print(f" -> Skip-Gram (NS) Final Loss: {sgnsFinalLoss:.2f}")
            
            #saving the 100 dim layout for the pca clusters later becuse 300 looks messy on a 2d graph
            if dimSize == 100 and winSize == 5:
                bestCbowMoed = cbowTrained
                bestSgnsMoed = sgnsTrained
                
            #saving the 300 dim one explicitly for the p1 report printout
            if dimSize == 300 and winSize == 5:
                best300DimMoed = sgnsTrained

    print("Taking one word from our vocabulary and printing its full 300-dimensional embedding vector")
    # we evalaute on the 300 dim moed we saved
    formattedVectorString = extractAndFormatThreeHundredDimensionalVectorForPrinting(best300DimMoed, "technology", wordToNumDict)
    print(formattedVectorString)

    print("\n========== TASK 3: SEMANTIC ANALYSIS ==========")
    print("1. Top 5 Nearest Neighbors:")
    testWordsToFindNeighborsFor = ['research', 'student', 'phd', 'exam']
    for testWord in testWordsToFindNeighborsFor:
        closestMatchList = performSemanticNearestNeighborMathEvaluation(bestSgnsMoed, testWord, wordToNumDict, numToWordDict, 5)#we evalaute on skipgram now becuse it usually handles bigger datasets better
        print(f"Skip-Gram closest words for '{testWord}': {closestMatchList}")
        
    print("\n2. Analogy Experiments:")
    analogy1 = tryToFindInterestingAnalogyMathematically(bestSgnsMoed, 'ug', 'btech', 'pg', wordToNumDict, numToWordDict)
    analogy2 = tryToFindInterestingAnalogyMathematically(bestSgnsMoed, 'btech', 'student', 'phd', wordToNumDict, numToWordDict)
    analogy3 = tryToFindInterestingAnalogyMathematically(bestSgnsMoed, 'institute', 'campus', 'department', wordToNumDict, numToWordDict)
    analogy4 = tryToFindInterestingAnalogyMathematically(bestSgnsMoed, 'undergraduate', 'btech', 'postgraduate', wordToNumDict, numToWordDict)
    print("Analogy 1:", analogy1)
    print("Analogy 2:", analogy2)
    print("Analogy 3:", analogy3)
    print("Analogy 4:", analogy4)
    
    
    print("\n========== TASK 4: VISUALIZATION ==========")
    print("Drawing the PCA plots for CBOW and Skip-gram to compare clusters. Check the popup window!")
    wordsToPlotOnMap = ['research', 'phd', 'btech', 'mtech', 'student', 'faculty', 'exam', 'course', 'campus', 'institute', 'department', 'academic']
    constructTwoDimensionalVisualMapUsingPrincipalComponentAnalysis(bestCbowMoed, bestSgnsMoed, wordsToPlotOnMap, wordToNumDict, "CBOW Clusters", "Skip-Gram (NS) Clusters")

if __name__ == "__main__":
    executeTheCompleteDataProcessingAndTrainingPipeline()