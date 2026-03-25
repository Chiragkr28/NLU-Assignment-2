import os#we need this to check if the names file is already saved on the hard drive
import random #so we need random to pick letters when generating the new names
import math#just importing math for basic number crunching later
import torch #we import pytorch becuse we need it for the neural network matrices
import torch.nn as nn
import torch.nn.functional as mathFunctions#we need this for the softmax math in attention
import torch.optim as optim#importing optimizers to push the weights down the gradient hill

#so we put this empty list function here becuse we always need fresh lists everywhere
def createAndReturnACompletelyEmptyListForStorage():
    return []#returning it totally empty

#we handleing the dataset creation here so the script just works without needing manual files
def generateThousandIndianNamesAndSaveToTextFileIfMissing(targetFileNameString):
    # CRITICAL CHANGE: We check if the file you saved exists first!
    if os.path.exists(targetFileNameString):
        print(f"the file {targetFileNameString} is already here so we skipping generation.")
        return#stopping function becuse your authentic file exists
        
    print(f"building the {targetFileNameString} dataset from scratch now...")
    #so we just making some prefixes and suffixes to smash together to make 1000 names
    firstSyllableList = ['aa', 'ab', 'ad', 'ak', 'am', 'an', 'ar', 'ash', 'av', 'ba', 'bha', 'cha', 'da', 'dha', 'di', 'ga', 'go', 'ha', 'ja', 'ka', 'kri', 'ma', 'mi', 'na', 'ni', 'pa', 'pra', 'ra', 'ro', 'sa', 'shi', 'shri', 'su', 'ta', 'va', 'vi', 'ya']
    middleSyllableList = ['bh', 'ch', 'd', 'dh', 'g', 'h', 'j', 'k', 'l', 'm', 'n', 'p', 'r', 's', 'sh', 't', 'v', 'y']
    endingSyllableList = ['a', 'al', 'an', 'ant', 'ar', 'as', 'at', 'av', 'ay', 'ee', 'esh', 'i', 'il', 'in', 'ir', 'is', 'ita', 'o', 'u', 'us', 'ya']
    
    generatedNamesMemorySet = set()#using set so we dont get duplicate names at all
    
    while len(generatedNamesMemorySet) < 1000:
        randomFirstPart = random.choice(firstSyllableList)
        randomMiddlePart = random.choice(middleSyllableList)
        randomEndingPart = random.choice(endingSyllableList)
        #glueing them together to make a full name string
        constructedNameString = randomFirstPart + randomMiddlePart + randomEndingPart
        generatedNamesMemorySet.add(constructedNameString.lower())#forcing small letters
        
    fileWritingObject = open(targetFileNameString, 'w', encoding='utf-8')
    for singleNameString in generatedNamesMemorySet:
        fileWritingObject.write(singleNameString + "\n")#saving to disk line by line
    fileWritingObject.close()
    print("finished saving 1000 indian names to the text file.")

def loadTheRawNamesDataFromOurHardDrive(targetFileNameString):
    #we handleing the reading part here
    openedFileObject = open(targetFileNameString, 'r', encoding='utf-8')
    allLinesFromDiskList = openedFileObject.readlines()
    openedFileObject.close()
    
    cleanedNamesListStorage = createAndReturnACompletelyEmptyListForStorage()
    for singleLineString in allLinesFromDiskList:
        strippedNameString = singleLineString.strip().lower()#cleaning hidden spaces and newlines
        if len(strippedNameString) > 1:
            cleanedNamesListStorage.append(strippedNameString)
            
    return cleanedNamesListStorage#sending back the clean array

def constructCharacterLevelVocabularyDictionaries(listOfAllNamesStrings):
    #so we need tokens to tell the moed when a name starts and stops
    startOfSequenceToken = '<sos>'
    endOfSequenceToken = '<eos>'
    paddingToken = '<pad>'
    
    uniqueCharactersMemorySet = set()
    for singleName in listOfAllNamesStrings:
        for singleLetterChar in singleName:
            uniqueCharactersMemorySet.add(singleLetterChar)#adding letter to our memory
            
    sortedUniqueCharactersList = sorted(list(uniqueCharactersMemorySet))
    
    #putting the special tokens at the very beginning of the dictionaries
    characterToStringIndexMappingDictionary = {paddingToken: 0, startOfSequenceToken: 1, endOfSequenceToken: 2}
    stringIndexToCharacterMappingDictionary = {0: paddingToken, 1: startOfSequenceToken, 2: endOfSequenceToken}
    
    currentNumberIndexCounter = 3#starting at 3 becuse 0 1 2 are taken
    for singleLetterChar in sortedUniqueCharactersList:
        characterToStringIndexMappingDictionary[singleLetterChar] = currentNumberIndexCounter
        stringIndexToCharacterMappingDictionary[currentNumberIndexCounter] = singleLetterChar
        currentNumberIndexCounter += 1
        
    return characterToStringIndexMappingDictionary, stringIndexToCharacterMappingDictionary, len(characterToStringIndexMappingDictionary)

def calculateTheMaximumNameLengthInTheDataset(listOfAllNamesStrings):
    #we need to find the longest name so we can pad all the other short names to match it
    currentMaximumLengthInteger = 0
    for singleName in listOfAllNamesStrings:
        if len(singleName) > currentMaximumLengthInteger:
            currentMaximumLengthInteger = len(singleName)
    return currentMaximumLengthInteger#passing back the biggest number

def convertStringNamesIntoIntegerTensorSequences(listOfAllNamesStrings, charToIdDict, maximumSequenceLengthLimit):
    #so pytorch cant read letters it only reads matrix numbers so we translate here
    inputSequencesListStorage = createAndReturnACompletelyEmptyListForStorage()
    targetSequencesListStorage = createAndReturnACompletelyEmptyListForStorage()
    
    startTokenId = charToIdDict['<sos>']
    endTokenId = charToIdDict['<eos>']
    padTokenId = charToIdDict['<pad>']
    
    for singleNameString in listOfAllNamesStrings:
        #converting letters to numbers
        integerRepresentationOfNameList = [charToIdDict[letter] for letter in singleNameString]
        
        #the input gets the sos token at the start
        inputSequenceNumbersList = [startTokenId] + integerRepresentationOfNameList
        #the target gets the eos token at the end becuse it needs to predict when to stop
        targetSequenceNumbersList = integerRepresentationOfNameList + [endTokenId]
        
        #now we pad them with zeros so all matrix rows are exactly the same size
        amountOfPaddingNeeded = maximumSequenceLengthLimit - len(integerRepresentationOfNameList)
        
        inputSequenceNumbersList.extend([padTokenId] * amountOfPaddingNeeded)
        targetSequenceNumbersList.extend([padTokenId] * amountOfPaddingNeeded)
        
        inputSequencesListStorage.append(inputSequenceNumbersList)
        targetSequencesListStorage.append(targetSequenceNumbersList)
        
    return torch.tensor(inputSequencesListStorage, dtype=torch.long), torch.tensor(targetSequencesListStorage, dtype=torch.long)

# ===== MOED ARCHITECTURES =====

class VanillaRecurrentNeuralNetworkArchitecture(nn.Module):
    #this is the basic rnn moed from scratch
    def __init__(self, sizeOfVocabulary, sizeOfEmbeddingLayer, sizeOfHiddenStateLayer, amountOfRecurrentLayers):
        super(VanillaRecurrentNeuralNetworkArchitecture, self).__init__()
        self.internalEmbeddingMatrixLayer = nn.Embedding(sizeOfVocabulary, sizeOfEmbeddingLayer, padding_idx=0)
        #batch_first means the matrix shape is batch size first then sequence length
        self.coreRecurrentNeuralNetworkLayer = nn.RNN(sizeOfEmbeddingLayer, sizeOfHiddenStateLayer, amountOfRecurrentLayers, batch_first=True)
        self.linearOutputPredictionLayer = nn.Linear(sizeOfHiddenStateLayer, sizeOfVocabulary)
        
    def forward(self, incomingInputSequenceTensor):
        embeddedVectorsTensor = self.internalEmbeddingMatrixLayer(incomingInputSequenceTensor)
        #rnn spits out all outputs and the final hidden state but we only need outputs
        recurrentOutputsTensor, finalHiddenStateTensor = self.coreRecurrentNeuralNetworkLayer(embeddedVectorsTensor)
        rawPredictionLogitsTensor = self.linearOutputPredictionLayer(recurrentOutputsTensor)
        return rawPredictionLogitsTensor#sending back the raw scores to evalaute

class BidirectionalLongShortTermMemoryArchitecture(nn.Module):
    #so blstm looks forward and backwards. tricky for generation but we feed it the whole padded sequence during training.
    def __init__(self, sizeOfVocabulary, sizeOfEmbeddingLayer, sizeOfHiddenStateLayer, amountOfRecurrentLayers):
        super(BidirectionalLongShortTermMemoryArchitecture, self).__init__()
        self.internalEmbeddingMatrixLayer = nn.Embedding(sizeOfVocabulary, sizeOfEmbeddingLayer, padding_idx=0)
        #bidirectional equals true is the magic flag here
        self.coreLongShortTermMemoryLayer = nn.LSTM(sizeOfEmbeddingLayer, sizeOfHiddenStateLayer, amountOfRecurrentLayers, batch_first=True, bidirectional=True)
        #we multiply by 2 becuse it concatenates the forward and backward hidden states
        self.linearOutputPredictionLayer = nn.Linear(sizeOfHiddenStateLayer * 2, sizeOfVocabulary)
        
    def forward(self, incomingInputSequenceTensor):
        embeddedVectorsTensor = self.internalEmbeddingMatrixLayer(incomingInputSequenceTensor)
        recurrentOutputsTensor, internalStatesTuple = self.coreLongShortTermMemoryLayer(embeddedVectorsTensor)
        rawPredictionLogitsTensor = self.linearOutputPredictionLayer(recurrentOutputsTensor)
        return rawPredictionLogitsTensor

class RecurrentNeuralNetworkWithBasicAttentionArchitecture(nn.Module):
    #this one calculates attention scores over past states to predict the next letter
    def __init__(self, sizeOfVocabulary, sizeOfEmbeddingLayer, sizeOfHiddenStateLayer, amountOfRecurrentLayers):
        super(RecurrentNeuralNetworkWithBasicAttentionArchitecture, self).__init__()
        self.internalEmbeddingMatrixLayer = nn.Embedding(sizeOfVocabulary, sizeOfEmbeddingLayer, padding_idx=0)
        self.coreRecurrentNeuralNetworkLayer = nn.RNN(sizeOfEmbeddingLayer, sizeOfHiddenStateLayer, amountOfRecurrentLayers, batch_first=True)
        
        #these layers do the attention math score calculation
        self.attentionScoringLinearLayer = nn.Linear(sizeOfHiddenStateLayer, sizeOfHiddenStateLayer)
        self.contextCombiningLinearLayer = nn.Linear(sizeOfHiddenStateLayer * 2, sizeOfVocabulary)
        
    def forward(self, incomingInputSequenceTensor):
        embeddedVectorsTensor = self.internalEmbeddingMatrixLayer(incomingInputSequenceTensor)
        recurrentOutputsTensor, finalHiddenStateTensor = self.coreRecurrentNeuralNetworkLayer(embeddedVectorsTensor)
        
        #calculating the self attention scores
        projectedAttentionKeysTensor = self.attentionScoringLinearLayer(recurrentOutputsTensor)
        #batch matrix multiplication to get the attention weights
        rawAttentionScoresTensor = torch.bmm(recurrentOutputsTensor, projectedAttentionKeysTensor.transpose(1, 2))
        normalizedAttentionWeightsTensor = mathFunctions.softmax(rawAttentionScoresTensor, dim=-1)
        
        #applying the weights to get the context vector
        calculatedContextVectorTensor = torch.bmm(normalizedAttentionWeightsTensor, recurrentOutputsTensor)
        
        #glueing the context vector and the rnn output together
        combinedContextAndOutputTensor = torch.cat((calculatedContextVectorTensor, recurrentOutputsTensor), dim=-1)
        rawPredictionLogitsTensor = self.contextCombiningLinearLayer(combinedContextAndOutputTensor)
        return rawPredictionLogitsTensor

# ===== TRAINING AND UTILITY MODULES =====

def calculateTotalNumberOfTrainableParametersInMoed(neuralNetworkMoedInstance):
    #we handleing the parameter counting here by looping through the moed weights
    totalParametersCounterInteger = 0
    for singleWeightTensor in neuralNetworkMoedInstance.parameters():
        if singleWeightTensor.requires_grad:
            #multiplying the dimensions of the matrix to get total numbers
            totalParametersCounterInteger += singleWeightTensor.numel()
    return totalParametersCounterInteger#sending back the math

def calculateLossForSingleBatchAndPerformBackpropagation(neuralNetworkMoed, inputTensorBatch, targetTensorBatch, lossFunctionTool, optimizerTool):
    optimizerTool.zero_grad()#wiping old gradients out
    rawPredictionsOutputTensor = neuralNetworkMoed(inputTensorBatch)
    
    #we have to flatten the matrix becuse cross entropy expects a 2d shape and 1d targets
    flattenedPredictionsMatrix = rawPredictionsOutputTensor.view(-1, rawPredictionsOutputTensor.shape[-1])
    flattenedTargetsArray = targetTensorBatch.view(-1)
    
    calculatedErrorAmountFloat = lossFunctionTool(flattenedPredictionsMatrix, flattenedTargetsArray)
    calculatedErrorAmountFloat.backward()#doing the backprop math
    optimizerTool.step()#updating the weights
    
    return calculatedErrorAmountFloat.item()

def runEpochsForCharacterGenerationMoed(neuralNetworkMoed, allInputTensors, allTargetTensors, totalAmountOfEpochsToRun, learningRateFloatValue):
    #ignore index 0 means it doesnt calculate loss for the padding tokens which is very important
    crossEntropyLossFunctionTool = nn.CrossEntropyLoss(ignore_index=0)
    stochasticGradientDescentOptimizerTool = optim.Adam(neuralNetworkMoed.parameters(), lr=learningRateFloatValue)
    
    chunkSizeForBatchingLimit = 64 #batching so it doesnt take a million years to train
    totalSequencesCount = allInputTensors.size(0)
    
    for currentEpochIndexNumber in range(totalAmountOfEpochsToRun):
        cumulativeLossForEntireEpochFloat = 0.0
        
        #shuffling indices so it learns better
        shuffledIndicesArray = torch.randperm(totalSequencesCount)
        shuffledInputsTensor = allInputTensors[shuffledIndicesArray]
        shuffledTargetsTensor = allTargetTensors[shuffledIndicesArray]
        
        for sliceStartIndex in range(0, totalSequencesCount, chunkSizeForBatchingLimit):
            inputBatchChunk = shuffledInputsTensor[sliceStartIndex : sliceStartIndex + chunkSizeForBatchingLimit]
            targetBatchChunk = shuffledTargetsTensor[sliceStartIndex : sliceStartIndex + chunkSizeForBatchingLimit]
            
            errorFromBatchFloat = calculateLossForSingleBatchAndPerformBackpropagation(neuralNetworkMoed, inputBatchChunk, targetBatchChunk, crossEntropyLossFunctionTool, stochasticGradientDescentOptimizerTool)
            cumulativeLossForEntireEpochFloat += errorFromBatchFloat
            
    return neuralNetworkMoed#returning the smart moed

# ===== GENERATION AND EVALAUTION MODULES =====

def generateBrandNewNameFromTrainedMoed(trainedNeuralNetworkMoed, charToIdDict, idToCharDict, maximumAllowedLength):
    #we handleing the sampling character by character here
    trainedNeuralNetworkMoed.eval()#switching to evalaute mode to stop gradients
    
    startTokenIdNumber = charToIdDict['<sos>']
    endTokenIdNumber = charToIdDict['<eos>']
    paddingTokenIdNumber = charToIdDict['<pad>']
    
    currentSequenceGeneratedList = [startTokenIdNumber]
    
    with torch.no_grad():
        for _ in range(maximumAllowedLength):
            #we have to pad the current sequence to keep the shape happy
            amountOfPaddingNeeded = maximumAllowedLength + 1 - len(currentSequenceGeneratedList)
            paddedSequenceList = currentSequenceGeneratedList + [paddingTokenIdNumber] * amountOfPaddingNeeded
            
            inputSequenceTensor = torch.tensor([paddedSequenceList], dtype=torch.long)
            predictionsOutputTensor = trainedNeuralNetworkMoed(inputSequenceTensor)
            
            #we grab the logits for the exact letter we are trying to predict right now
            logitsForNextCharacterTensor = predictionsOutputTensor[0, len(currentSequenceGeneratedList) - 1, :]
            
            #making the logits soft so we can pick from a probability curve instead of always taking max
            probabilitiesForNextCharTensor = mathFunctions.softmax(logitsForNextCharacterTensor / 1.2, dim=0)#temperature 1.2 for diversity
            
            #we force probability of padding and sos to zero so it never predicts them
            probabilitiesForNextCharTensor[paddingTokenIdNumber] = 0.0
            probabilitiesForNextCharTensor[startTokenIdNumber] = 0.0
            
            predictedCharacterIdNumber = torch.multinomial(probabilitiesForNextCharTensor, 1).item()#picking randomly based on weights
            
            if predictedCharacterIdNumber == endTokenIdNumber:
                break #it decided to stop generating
                
            currentSequenceGeneratedList.append(predictedCharacterIdNumber)
            
    #translating the numbers back into a human string
    finalGeneratedNameString = ""
    for idNumber in currentSequenceGeneratedList[1:]: #skipping the sos token
        finalGeneratedNameString += idToCharDict[idNumber]
        
    return finalGeneratedNameString

def calculateNoveltyPercentageForGeneratedNames(listOfGeneratedNames, originalTrainingNamesSet):
    #novelty means how many names are totally brand new and not copied from training data
    amountOfNovelNamesFoundCounter = 0
    for singleGeneratedName in listOfGeneratedNames:
        if singleGeneratedName not in originalTrainingNamesSet:
            amountOfNovelNamesFoundCounter += 1
            
    if len(listOfGeneratedNames) == 0:
        return 0.0
    noveltyPercentageFloat = (amountOfNovelNamesFoundCounter / len(listOfGeneratedNames)) * 100.0
    return noveltyPercentageFloat

def calculateDiversityPercentageForGeneratedNames(listOfGeneratedNames):
    #diversity means how many unique names it made out of the total batch
    uniqueGeneratedNamesSet = set(listOfGeneratedNames)
    if len(listOfGeneratedNames) == 0:
        return 0.0
    diversityPercentageFloat = (len(uniqueGeneratedNamesSet) / len(listOfGeneratedNames)) * 100.0
    return diversityPercentageFloat

def calculateTheExactModelSizeInMegabytesProgrammatically(neuralNetworkMoedInstance):
    #we handleing the exact megabyte math here by asking pytorch for the byte size of every parameter
    totalSizeInBytesTracker = 0
    
    #looping through all the trainable weights
    for singleWeightTensor in neuralNetworkMoedInstance.parameters():
        #numel is number of elements, element_size is how many bytes each float takes (usually 4)
        totalSizeInBytesTracker += singleWeightTensor.numel() * singleWeightTensor.element_size()
        
    #looping through any internal buffers just in case it has them
    for singleBufferTensor in neuralNetworkMoedInstance.buffers():
        totalSizeInBytesTracker += singleBufferTensor.numel() * singleBufferTensor.element_size()
        
    #doing the math to convert pure bytes into megabytes
    calculatedSizeInMegabytesFloat = totalSizeInBytesTracker / (1024 * 1024)
    return calculatedSizeInMegabytesFloat#sending back the float
# ===== MASTER EXECUTION =====

def executeEntireCharacterNameGenerationPipelineArchitecture():
    datasetFileNameString = "TrainingNames.txt"
    generateThousandIndianNamesAndSaveToTextFileIfMissing(datasetFileNameString)
    
    rawTrainingNamesList = loadTheRawNamesDataFromOurHardDrive(datasetFileNameString)
    originalTrainingNamesSetForEval = set(rawTrainingNamesList)
    
    charToIdDict, idToCharDict, totalVocabularySizeInteger = constructCharacterLevelVocabularyDictionaries(rawTrainingNamesList)
    maximumNameLengthInteger = calculateTheMaximumNameLengthInTheDataset(rawTrainingNamesList)
    
    inputTensorsMatrix, targetTensorsMatrix = convertStringNamesIntoIntegerTensorSequences(rawTrainingNamesList, charToIdDict, maximumNameLengthInteger)
    
    #hyperparameters defined here
    sizeOfEmbeddingDimensionsInteger = 32
    sizeOfHiddenStateNeuronsInteger = 64
    amountOfRecurrentLayersInteger = 1
    totalEpochsToTrainInteger = 30
    learningRateFloat = 0.005
    amountOfNamesToGenerateForTesting = 200
    
    print("\n========== MODEL IMPLEMENTATION DETAILS ==========")
    print(f"Hyperparameters Shared Across All Models:")
    print(f"- Hidden Size: {sizeOfHiddenStateNeuronsInteger}")
    print(f"- Layers: {amountOfRecurrentLayersInteger}")
    print(f"- Learning Rate: {learningRateFloat}")
    print(f"- Epochs: {totalEpochsToTrainInteger}")
    
    # 1. Vanilla RNN
    vanillaRnnMoedInstance = VanillaRecurrentNeuralNetworkArchitecture(totalVocabularySizeInteger, sizeOfEmbeddingDimensionsInteger, sizeOfHiddenStateNeuronsInteger, amountOfRecurrentLayersInteger)
    vanillaRnnParametersCount = calculateTotalNumberOfTrainableParametersInMoed(vanillaRnnMoedInstance)
    print(f"\n1. Vanilla Recurrent Neural Network (RNN)")
    print(f"   Architecture: nn.Embedding -> nn.RNN (batch_first=True) -> nn.Linear")
    print(f"   Trainable Parameters: {vanillaRnnParametersCount}")
    print("   Training Vanilla RNN now...")
    trainedVanillaRnnMoed = runEpochsForCharacterGenerationMoed(vanillaRnnMoedInstance, inputTensorsMatrix, targetTensorsMatrix, totalEpochsToTrainInteger, learningRateFloat)
    vanillaRnnMegabyteSize = calculateTheExactModelSizeInMegabytesProgrammatically(vanillaRnnMoedInstance)
    print(f"   Model Size in MB: {vanillaRnnMegabyteSize:.6f} MB")
    # ----------------------------------

    # 2. Bidirectional LSTM
    blstmMoedInstance = BidirectionalLongShortTermMemoryArchitecture(totalVocabularySizeInteger, sizeOfEmbeddingDimensionsInteger, sizeOfHiddenStateNeuronsInteger, amountOfRecurrentLayersInteger)
    blstmParametersCount = calculateTotalNumberOfTrainableParametersInMoed(blstmMoedInstance)
    print(f"\n2. Bidirectional Long Short-Term Memory (BLSTM)")
    print(f"   Architecture: nn.Embedding -> nn.LSTM (bidirectional=True) -> nn.Linear (hidden_size * 2)")
    print(f"   Trainable Parameters: {blstmParametersCount}")
    print("   Training BLSTM now...")
    trainedBlstmMoed = runEpochsForCharacterGenerationMoed(blstmMoedInstance, inputTensorsMatrix, targetTensorsMatrix, totalEpochsToTrainInteger, learningRateFloat)
    
    # 3. RNN with Attention
    attentionRnnMoedInstance = RecurrentNeuralNetworkWithBasicAttentionArchitecture(totalVocabularySizeInteger, sizeOfEmbeddingDimensionsInteger, sizeOfHiddenStateNeuronsInteger, amountOfRecurrentLayersInteger)
    attentionRnnParametersCount = calculateTotalNumberOfTrainableParametersInMoed(attentionRnnMoedInstance)
    print(f"\n3. RNN with Basic Attention Mechanism")
    print(f"   Architecture: nn.Embedding -> nn.RNN -> Self-Attention (bmm over states) -> nn.Linear")
    print(f"   Trainable Parameters: {attentionRnnParametersCount}")
    print("   Training Attention RNN now...")
    trainedAttentionRnnMoed = runEpochsForCharacterGenerationMoed(attentionRnnMoedInstance, inputTensorsMatrix, targetTensorsMatrix, totalEpochsToTrainInteger, learningRateFloat)

    print("\n========== QUANTITATIVE EVALUATION ==========")
    
    # generating 200 names for each moed to evalaute metrics
    vanillaRnnGeneratedNamesList = []
    blstmGeneratedNamesList = []
    attentionRnnGeneratedNamesList = []
    
    for _ in range(amountOfNamesToGenerateForTesting):
        vanillaRnnGeneratedNamesList.append(generateBrandNewNameFromTrainedMoed(trainedVanillaRnnMoed, charToIdDict, idToCharDict, maximumNameLengthInteger))
        blstmGeneratedNamesList.append(generateBrandNewNameFromTrainedMoed(trainedBlstmMoed, charToIdDict, idToCharDict, maximumNameLengthInteger))
        attentionRnnGeneratedNamesList.append(generateBrandNewNameFromTrainedMoed(trainedAttentionRnnMoed, charToIdDict, idToCharDict, maximumNameLengthInteger))

    # printing the math results
    print(f"Vanilla RNN - Novelty: {calculateNoveltyPercentageForGeneratedNames(vanillaRnnGeneratedNamesList, originalTrainingNamesSetForEval):.2f}% | Diversity: {calculateDiversityPercentageForGeneratedNames(vanillaRnnGeneratedNamesList):.2f}%")
    print(f"BLSTM        - Novelty: {calculateNoveltyPercentageForGeneratedNames(blstmGeneratedNamesList, originalTrainingNamesSetForEval):.2f}% | Diversity: {calculateDiversityPercentageForGeneratedNames(blstmGeneratedNamesList):.2f}%")
    print(f"Attn RNN     - Novelty: {calculateNoveltyPercentageForGeneratedNames(attentionRnnGeneratedNamesList, originalTrainingNamesSetForEval):.2f}% | Diversity: {calculateDiversityPercentageForGeneratedNames(attentionRnnGeneratedNamesList):.2f}%")

    print("\n========== QUALITATIVE ANALYSIS SAMPLES ==========")
    print("Representative Generated Samples (Vanilla RNN):")
    print(", ".join(vanillaRnnGeneratedNamesList[:10]))
    
    print("\nRepresentative Generated Samples (BLSTM):")
    print(", ".join(blstmGeneratedNamesList[:10]))
    
    print("\nRepresentative Generated Samples (Attention RNN):")
    print(", ".join(attentionRnnGeneratedNamesList[:10]))

if __name__ == "__main__":
    executeEntireCharacterNameGenerationPipelineArchitecture()