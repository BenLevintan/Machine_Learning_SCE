# Machine Learning Homework 1

### Overview
In this homework assignment, you will implement the k-Nearest Neighbors (kNN) algorithm as presented in Lecture 1. This implementation will support binary classification tasks only (no multiclass or regression problems). All input features are numeric, and the Euclidean distance measure will be used. The primary hyperparameter for this algorithm is the neighborhood size, "k".

### Requirements
- **Binary Classification**: The implementation must support binary classification tasks.
- **Numeric Features**: All input features will be numeric, with varying numbers of input features.
- **Distance Measure**: Use the Euclidean distance as the distance measure.
- **Hyperparameter**: The algorithm needs to support the neighborhood size "k".
- **Dataset Structure**: The training set's final column includes the class label (1 or 0). The test set structure is similar, but without the class label.
- **Output**: For each instance in the test set, return the probability of the positive class ("1"). For example, if k=3 and two of the nearest neighbors are positive, return 2/3.

### Implementation Details
- **Normalization**: Normalize input features to a range between 0 and 1 before prediction. Use the boundary ranges from the training set for normalization.
- **Method to Implement**: Implement the `kNN_predict()` method which takes three inputs:
  1. Path to the training set.
  2. Path to the test set.
  3. The value of k.
  
  The method should return a list of probabilities for each instance in the test set.
  
### Steps
1. **Normalize Data**: Normalize the input features individually to a range between 0 and 1, considering only the boundary ranges from the training set.
2. **Calculate Euclidean Distance**: Compute the Euclidean distance between test instances and training instances.
3. **Predict Class Probabilities**: For each test instance, determine the class probabilities based on the k nearest neighbors.
4. **Implement `kNN_predict()` Method**:
   - Input: Paths to training and test sets, and the value of k.
   - Output: List of probabilities for each instance in the test set.
5. **Main Function**: Write a main function to:
   - Load the dataset.
   - Call `kNN_predict` with k=5.
   - Print the predicted class probabilities for the first 5 instances in the test set.
