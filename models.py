import math
import nn


import util
###########################################################################
class NaiveBayesDigitClassificationModel(object):

    def __init__(self):
        self.conditionalProb = None
        self.prior = None
        self.features = None
        self.k = 1 # this is the smoothing parameter, ** use it in your train method **
        self.automaticTuning = True # Look at this flag to decide whether to choose k automatically ** use this in your train method **
        self.legalLabels = range(10)

    def train(self, dataset):
        # this is a list of all features in the training set.
        self.features = list(set([f for datum in dataset.trainingData for f in datum.keys()]))

        kgrid = [0.00005, 0.0001, 0.0005, 0.001, 0.005, 0.01, 0.02, 0.05, 0.5, 1, 5]
        self.trainAndTune(dataset, kgrid)

    def trainAndTune(self, dataset, kgrid):
        """
        Trains the classifier by collecting counts over the training data, and
        stores the Laplace smoothed estimates so that they can be used to classify.
        Evaluate each value of k in kgrid to choose the smoothing parameter
        that gives the best accuracy on the held-out validationData.

        trainingData and validationData are lists   of feature Counters. The corresponding
        label lists contain the correct label for each datum.

        To get the list of all possible features or labels, use self.features and
        self.legalLabels.
        """
        trainingData = dataset.trainingData
        trainingLabels = dataset.trainingLabels
        validationData = dataset.validationData
        validationLabels = dataset.validationLabels

        bestAccuracyCount = -1  # best accuracy so far on validation set
        #Common training - get all counts from training data
        #We only do it once - save computation in tuning smoothing parameter
        commonPrior = util.Counter()  # Prior probability over labels
        commonConditionalProb = util.Counter()  #Conditional probability of feature feat being 1 indexed by (feat, label)
        commonCounts = util.Counter()  #how many time I have seen feature 'feat' with label 'y' whether inactive or active
        bestParams = (commonPrior, commonConditionalProb, kgrid[0])  # used for smoothing part  trying various Laplace factors kgrid

        for i in range(len(trainingData)):
            datum = trainingData[i]
            label = int(trainingLabels[i])
            "*** YOUR CODE HERE to complete populating commonPrior, commonCounts, and commonConditionalProb ***"
            commonPrior[label] += 1

            # for each feature count how many times it shows up with each label
            for feature, value in datum.items():
                commonCounts[(feature, label)] += 1

                # add if feature active
                if value > 0:
                    commonConditionalProb[(feature, label)] += 1

        for k in kgrid:  # smoothing parameter tuning loop
            prior = util.Counter()
            conditionalProb = util.Counter()
            counts = util.Counter()

            # get counts from common training step
            for key, val in commonPrior.items():
                prior[key] += val
            for key, val in commonCounts.items():
                counts[key] += val
            for key, val in commonConditionalProb.items():
                conditionalProb[key] += val

            # smoothing:
            for label in self.legalLabels:
                for feature in self.features:
                    "*** YOUR CODE HERE to update conditionalProb and counts using Lablace smoothing ***"
                    # add smoothing
                    conditionalProb[(feature, label)] += k

                    # 2 because binary outcomes (1 or 0)
                    counts[(feature, label)] += 2 * k

            # normalizing:
            prior.normalize()
            "**** YOUR CODE HERE to normalize conditionalProb "
            for key, count in conditionalProb.items():
                # normalize conditional probability per feature,label pair
                conditionalProb[key] = count / counts[key]


            self.prior = prior
            self.conditionalProb = conditionalProb

            # evaluating performance on validation
            predictions = self.classify(validationData)
            accuracyCount = [predictions[i] == validationLabels[i] for i in range(len(validationLabels))].count(True)

            print("Performance on validation set for k=%f: (%.1f%%)" % (
            k, 100.0 * accuracyCount / len(validationLabels)))
            if accuracyCount > bestAccuracyCount:
                bestParams = (prior, conditionalProb, k)
                bestAccuracyCount = accuracyCount
            # end of automatic tuning loop

        self.prior, self.conditionalProb, self.k = bestParams
        print("Best Performance on validation set for k=%f: (%.1f%%)" % (
            self.k, 100.0 * bestAccuracyCount / len(validationLabels)))


    def classify(self, testData):
        """
        Classify the data based on the posterior distribution over labels.
        You shouldn't modify this method.
        """
        guesses = []
        self.posteriors = [] # Log posteriors are stored for later data analysis
        for datum in testData:
            ("***YOUR CODE HERE***  use calculateLogJointProbabilities() to compute posterior per datum  and use"
             "it to find best guess digit for datum and at the end accumulate in self.posteriors for later use")
            # calculate all log joint posteriors per datum
            posterior = self.calculateLogJointProbabilities(datum)

            # pick label with the highest log score
            predictedLabel = posterior.argMax()

            # save it to guesses
            guesses.append(predictedLabel)

            # save it for for later data analysis
            self.posteriors.append(posterior)

        return guesses

    def calculateLogJointProbabilities(self, datum):
        """
        Returns the log-joint distribution over legal labels and the datum.
        Each log-probability should be stored in the log-joint counter, e.g.
        logJoint[3] = <Estimate of log( P(Label = 3, datum) )>

        To get the list of all possible features or labels, use self.features and
        self.legalLabels.
        """
        logJoint = util.Counter()

        for label in self.legalLabels:
            "*** YOUR CODE HERE, to populate logJoint() list ***"
            # stores log joint probability per label
            logJoint[label] = math.log(self.prior[label])

            # compute log likelihood given the data, add log probs
            for feature, value in datum.items():

                # if feature is active
                if value > 0:
                    logJoint[label] += math.log(self.conditionalProb[feature, label])

                # otherwise feature inactive
                else:
                    logJoint[label] += math.log(1 - self.conditionalProb[feature, label])
        return logJoint

################################################################################3
class PerceptronModel(object):
    def __init__(self, dimensions):
        """
        Initialize a new Perceptron instance.

        A perceptron classifies data points as either belonging to a particular
        class (+1) or not (-1). `dimensions` is the dimensionality of the data.
        For example, dimensions=2 would mean that the perceptron must classify
        2D points.
        """
        self.w = nn.Parameter(1, dimensions)

    def get_weights(self):
        """
        Return a Parameter instance with the current weights of the perceptron.
        """
        return self.w

    def run(self, x):
        """
        Calculates the score assigned by the perceptron to a data point x.

        Inputs:
            x: a node with shape (1 x dimensions)
        Returns: a node containing a single number (the score)
        """
        "*** YOUR CODE HERE ***"
        return nn.DotProduct(self.w, x)

    def get_prediction(self, x):
        """
        Calculates the predicted class for a single data point `x`.

        Returns: 1 or -1
        """
        "*** YOUR CODE HERE ***"
        score = nn.as_scalar(self.run(x))

        if score >= 0:
            return 1
        else:
            return -1

    def train(self, dataset):
        """
        Train the perceptron until convergence.
        """
        "*** YOUR CODE HERE ***"

        misclassified = True

        # train until no misclassifications left
        while misclassified:
            misclassified = False

            # iterate over 1 data point at a time
            for x, label in dataset.iterate_once(1):
                # predicted label
                yHat = self.get_prediction(x)

                # actual label
                y = nn.as_scalar(label)

                # update weights if wrong
                if yHat != y:
                    self.w.update(x, y)

                    #check condition
                    misclassified = True

########################################################################33
class RegressionModel(object):
    """
    A neural network model for approximating a function that maps from real
    numbers to real numbers. The network should be sufficiently large to be able
    to approximate sin(x) on the interval [-2pi, 2pi] to reasonable precision.
    """
    def __init__(self):
        # Initialize your model parameters here. Here you setup the architecture of your NN, meaning how many
        # layers and corresponding weights, what is the batch_size, and learning_rate.
        "*** YOUR CODE HERE ***"
        self.batchSize = 50
        self.learningRate = 0.05

        # first layer
        self.W1 = nn.Parameter(1, 200)
        self.B1 = nn.Parameter(1, 200)

        # second layer
        self.W2 = nn.Parameter(200, 100)
        self.B2 = nn.Parameter(1, 100)

        # third layer / output layer
        self.W3 = nn.Parameter(100, 1)
        self.B3 = nn.Parameter(1, 1)

        # group parameters
        self.parameters = [self.W1, self.B1,
                           self.W2, self.B2,
                           self.W3, self.B3]

    def run(self, x):
        """
        Runs the model for a batch of examples.
        Inputs:
            x: a node with shape (batch_size x 1)
        Returns:
            A node with shape (batch_size x 1) containing predicted y-values
        """
        "*** YOUR CODE HERE ***"
        firstLayer = nn.ReLU(nn.AddBias(nn.Linear(x, self.W1), self.B1))

        secondLayer = nn.ReLU(nn.AddBias(nn.Linear(firstLayer, self.W2), self.B2))

        outputLayer = nn.AddBias(nn.Linear(secondLayer, self.W3), self.B3)

        return outputLayer


    def get_loss(self, x, y):
        """
        Computes the loss for a batch of examples.

        Inputs:
            x: a node with shape (batch_size x 1)
            y: a node with shape (batch_size x 1), containing the true y-values
                to be used for training
        Returns: a loss node
        """
        "*** YOUR CODE HERE ***"
        yHat = self.run(x)

        # mean squared loss
        return nn.SquareLoss(yHat, y)

    def train(self, dataset):
        """
            Trains the model.
        """
        "*** YOUR CODE HERE ***"
        loss = float('inf')

        # model training which stops when loss is low enough
        while loss >= 0.01:
            for x, y in dataset.iterate_once(self.batchSize):
                # forward pass
                loss = self.get_loss(x, y)

                # backward pass
                gradients = nn.gradients(loss, self.parameters)

                # typecast so u pass as float and not node and avoid spending a bajillion minutes figuring out why.
                loss = nn.as_scalar(loss)

                # update each param (param = param - learningRate * gradient)
                for i in range(len(self.parameters)):
                    self.parameters[i].update(gradients[i], -self.learningRate)

##########################################################################
class DigitClassificationModel(object):
    """
    A second model for handwritten digit classification using the MNIST dataset.

    Each handwritten digit is a 28x28 pixel grayscale image, which is flattened
    into a 784-dimensional vector for the purposes of this model. Each entry in
    the vector is a floating point number between 0 and 1.

    The goal is to classify each digit into one of 10 classes (number 0 through 9).

    (See RegressionModel for more information about the APIs of different
    methods here. We recommend that you implement the RegressionModel before
    working on this part of the project.)
    """
    def __init__(self):
        # Initialize your model parameters here
        "*** YOUR CODE HERE ***"
        self.batchSize = 100
        self.learningRate = 0.1

        # first layer
        self.W1 = nn.Parameter(784, 400)
        self.B1 = nn.Parameter(1, 400)

        # second layer
        self.W2 = nn.Parameter(400, 200)
        self.B2 = nn.Parameter(1, 200)

        # third layer
        self.W3 = nn.Parameter(200, 50)
        self.B3 = nn.Parameter(1, 50)

        # fourth layer / output layer
        self.W4 = nn.Parameter(50, 10)
        self.B4 = nn.Parameter(1, 10)

        # group params
        self.parameters = [self.W1, self.B1,
                           self.W2, self.B2,
                           self.W3, self.B3,
                           self.W4, self.B4]

    def run(self, x):
        """
        Runs the model for a batch of examples.

        Your model should predict a node with shape (batch_size x 10),
        containing scores. Higher scores correspond to greater probability of
        the image belonging to a particular class.

        Inputs:
            x: a node with shape (batch_size x 784)
        Output:
            A node with shape (batch_size x 10) containing predicted scores
                (also called logits)
        """
        "*** YOUR CODE HERE ***"
        firstLayer = nn.ReLU(nn.AddBias(nn.Linear(x, self.W1), self.B1))

        secondLayer = nn.ReLU(nn.AddBias(nn.Linear(firstLayer, self.W2), self.B2))

        thirdLayer = nn.ReLU(nn.AddBias(nn.Linear(secondLayer, self.W3), self.B3))

        # fourth / output layer aka logit
        logit = nn.AddBias(nn.Linear(thirdLayer, self.W4), self.B4)

        return logit

    def get_loss(self, x, y):
        """
        Computes the loss for a batch of examples.

        The correct labels `y` are represented as a node with shape
        (batch_size x 10). Each row is a one-hot vector encoding the correct
        digit class (0-9).

        Inputs:
            x: a node with shape (batch_size x 784)
            y: a node with shape (batch_size x 10)
        Returns: a loss node
        """
        "*** YOUR CODE HERE ***"
        yHat = self.run(x)

        return nn.SoftmaxLoss(yHat, y)

    def train(self, dataset):
        """
        Trains the model.
        """
        "*** YOUR CODE HERE ***"
        accuracy = 0.0

        # model training which stops when validation accuracy is high enough
        while accuracy < 0.976:
            for x, y in dataset.iterate_once(self.batchSize):
                # forward pass
                loss = self.get_loss(x, y)

                # backward pass
                gradients = nn.gradients(loss, self.parameters)

                # update each param (param = param - learningRate * gradient)
                for i in range(len(self.parameters)):
                    self.parameters[i].update(gradients[i], -self.learningRate)

            accuracy = dataset.get_validation_accuracy()

###################################################################################
class LanguageIDModel(object):
    """
    A model for language identification at a single-word granularity.

    (See RegressionModel for more information about the APIs of different
    methods here. We recommend that you implement the RegressionModel before
    working on this part of the project.)
    """
    def __init__(self):
        # Our dataset contains words from five different languages, and the
        # combined alphabets of the five languages contain a total of 47 unique
        # characters.
        # You can refer to self.num_chars or len(self.languages) in your code
        self.num_chars = 47
        self.languages = ["English", "Spanish", "Finnish", "Dutch", "Polish"]

        # Initialize your model parameters here
        "*** YOUR CODE HERE ***"
        self.batchSize = 100
        self.learningRate = 0.1

        # transforms each char into hidden representation
        self.inputW = nn.Parameter(self.num_chars, 300)

        # creates initial hidden state
        self.initialW = nn.Parameter(self.num_chars, 300)
        self.initialB = nn.Parameter(1, 300)

        # updates hidden state
        self.hiddenW = nn.Parameter(300, 300)
        self.hiddenB = nn.Parameter(1, 300)

        # generates output scores
        self.outputW = nn.Parameter(300, len(self.languages))
        self.outputB = nn.Parameter(1, len(self.languages))

        # group params
        self.parameters = [self.initialW,
                           self.initialB,
                           self.inputW,
                           self.hiddenW,
                           self.hiddenB,
                           self.outputW,
                           self.outputB]

    def run(self, xs):
        """
        Runs the model for a batch of examples.

        Although words have different lengths, our data processing guarantees
        that within a single batch, all words will be of the same length (L).

        Here `xs` will be a list of length L. Each element of `xs` will be a
        node with shape (batch_size x self.num_chars), where every row in the
        array is a one-hot vector encoding of a character. For example, if we
        have a batch of 8 three-letter words where the last word is "cat", then
        xs[1] will be a node that contains a 1 at position (7, 0). Here the
        index 7 reflects the fact that "cat" is the last word in the batch, and
        the index 0 reflects the fact that the letter "a" is the initial (0th)
        letter of our combined alphabet for this task.

        Your model should use a Recurrent Neural Network to summarize the list
        `xs` into a single node of shape (batch_size x hidden_size), for your
        choice of hidden_size. It should then calculate a node of shape
        (batch_size x 5) containing scores, where higher scores correspond to
        greater probability of the word originating from a particular language.

        Inputs:
            xs: a list with L elements (one per character), where each element
                is a node with shape (batch_size x self.num_chars)
        Returns:
            A node with shape (batch_size x 5) containing predicted scores
                (also called logits)
        """
        "*** YOUR CODE HERE ***"
        # transform first character, add initial bias
        hiddenState = nn.ReLU(nn.AddBias(nn.Linear(xs[0], self.initialW), self.initialB))

        # go thru rest of the word
        for char in xs[1:]:
            # apply linear transformations to the char and prev hidden state
            transformedChar = nn.Linear(char, self.inputW)
            transformedPrevHidden = nn.Linear(hiddenState, self.hiddenW)

            # combine transformations
            combined = nn.Add(transformedChar, transformedPrevHidden)

            # add bias and apply relu to get new hidden state
            hiddenState = nn.ReLU(nn.AddBias(combined, self.hiddenB))

        # use hidden state to produce output scores
        logit = nn.AddBias(nn.Linear(hiddenState, self.outputW), self.outputB)

        return logit

    def get_loss(self, xs, y):
        """
        Computes the loss for a batch of examples.

        The correct labels `y` are represented as a node with shape
        (batch_size x 5). Each row is a one-hot vector encoding the correct
        language.

        Inputs:
            xs: a list with L elements (one per character), where each element
                is a node with shape (batch_size x self.num_chars)
            y: a node with shape (batch_size x 5)
        Returns: a loss node
        """
        "*** YOUR CODE HERE ***"
        yHat = self.run(xs)

        return nn.SoftmaxLoss(yHat, y)

    def train(self, dataset):
        """
        Trains the model.
        """
        "*** YOUR CODE HERE ***"
        "*** hint: User get_validation_accuracy() to decide when to finish learning ***"
        accuracy = 0.0

        # model training which stops when validation accuracy is high enough
        while accuracy < 0.86:
            for x, y in dataset.iterate_once(self.batchSize):
                # forward pass
                loss = self.get_loss(x, y)

                # backward pass
                gradients = nn.gradients(loss, self.parameters)

                # update each param (param = param - learningRate * gradient)
                for i in range(len(self.parameters)):
                    self.parameters[i].update(gradients[i], -self.learningRate)

            accuracy = dataset.get_validation_accuracy()
