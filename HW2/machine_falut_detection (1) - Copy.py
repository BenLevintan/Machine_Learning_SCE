# Names: Yoav Kivity, Ben Levintan
# ID: 206745531, 318181831

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import accuracy_score, precision_score, recall_score, confusion_matrix
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier


# Step 1 - Load file
def load_csv(path):
    data = pd.read_csv(path)
    return data


# Step 2 - Drop unnecessary columns
def remove_columns(data, drop_cols):
    data = data.drop(columns=drop_cols)
    return data


# Step 3 - Set target value
def set_target_and_print(data, target_col_name):
    target = data[target_col_name]
    target_amount = target.value_counts()
    print(target_amount)
    data = data.drop(columns=[target_col_name])  # Drop target column from features
    return target, data


# Step 4 - Convert categorical to numeric values
def convert_categorical_to_numeric(convert, data):
    data['Type'] = data['Type'].map(convert)
    # print(data['Type'])
    return data


# Step 5 - Normalize data
def normalize_data(data):
    scaler = MinMaxScaler()
    normalized = scaler.fit_transform(data)  # Return a numpy object
    normalized = pd.DataFrame(normalized, columns=data.columns)  # Convert the numpy object back to pd
    return normalized


# Step 6 - Split data into test and train
def split_train_test(data, target):
    xtrain, xtest, ytrain, ytest = train_test_split(data, target, test_size=0.2, random_state=42)
    return xtrain, xtest, ytrain, ytest


# Step 6 - Train regression model
def train_logistic_regression(xtrain, ytrain, model_name, knn_number=None, max_depth=None):
    if model_name == "LogisticRegression":
        model = LogisticRegression()
    elif model_name == "DecisionTreeClassifier":
        model = DecisionTreeClassifier(max_depth=max_depth)
    elif model_name == "KNeighborsClassifier":
        model = KNeighborsClassifier(n_neighbors=knn_number)

    model.fit(xtrain, ytrain)  # Does it fit different for modle type?
    return model


# Step 6 - print model coefficients
def print_coefficients(model):
    print(str(model.coef_) + "\n\n")


# Step 6 - calc test model evaluation  // added retun
def calc_evaluation(model, xtrain, xtest, ytrain, ytest):
    test_measures = []
    train_measures = []
    # Train evaluation
    print("Train evaluation parameters:")
    y_train_pred = model.predict(xtrain)
    train_accuracy = accuracy_score(ytrain, y_train_pred)
    train_precision = precision_score(ytrain, y_train_pred)
    train_recall = recall_score(ytrain, y_train_pred)
    train_confusion = confusion_matrix(ytrain, y_train_pred)

    # Append the measures to the list
    train_measures.append({
        'accuracy': train_accuracy,
        'precision': train_precision,
        'recall': train_recall,
        'confusion_matrix': train_confusion
    })

    print(f"train_accuracy:\t{train_accuracy}")
    print(f"train_precision:\t{train_precision}")
    print(f"train_recall:\t{train_recall}")
    print(f"train_confusion:\n{train_confusion}\n")

    # Test evaluation
    print("Test evaluation parameters:")
    y_test_pred = model.predict(xtest)
    test_accuracy = accuracy_score(ytest, y_test_pred)
    test_precision = precision_score(ytest, y_test_pred)
    test_recall = recall_score(ytest, y_test_pred)
    test_confusion = confusion_matrix(ytest, y_test_pred)

    test_measures.append({
        'accuracy': test_accuracy,
        'precision': test_precision,
        'recall': test_recall,
        'confusion_matrix': test_confusion
    })

    print(f"test_accuracy:\t{test_accuracy}")
    print(f"test_precision:\t{test_precision}")
    print(f"test_recall:\t{test_recall}")
    print(f"test_confusion:\n{test_confusion}\n")

    return train_measures, test_measures


# Ben: added return here too
def train_evaluate(data, target, model_type, knn_number=None, max_depth=None):
    xtrain, xtest, ytrain, ytest = split_train_test(data, target)
    model = train_logistic_regression(xtrain, ytrain, model_type, knn_number, max_depth)
    if model_type == "LogisticRegression":
        print_coefficients(model)
    # return values of clac_evaluation
    return calc_evaluation(model, xtrain, xtest, ytrain, ytest)


def create_regression_comparison(full_data_regression, partial_data_regression):
    data = {
        'Metric': ['Accuracy', 'Precision', 'Recall'],
        'Full Data Train': [full_data_regression[0][0]['accuracy'], full_data_regression[0][0]['precision'],
                            full_data_regression[0][0]['recall']],
        'Full Data Test': [full_data_regression[1][0]['accuracy'], full_data_regression[1][0]['precision'],
                           full_data_regression[1][0]['recall']],
        'Partial Data Train': [partial_data_regression[0][0]['accuracy'], partial_data_regression[0][0]['precision'],
                               partial_data_regression[0][0]['recall']],
        'Partial Data Test': [partial_data_regression[1][0]['accuracy'], partial_data_regression[1][0]['precision'],
                              partial_data_regression[1][0]['recall']]
    }
    return pd.DataFrame(data)


def create_decision_tree_comparison(Decision_Tree_list, tree_depth_values):
    data = {'Metric': ['Accuracy', 'Precision', 'Recall', 'Model']}
    for i, depth in enumerate(tree_depth_values):
        data[f'Depth {depth} Train'] = [Decision_Tree_list[i][0]['accuracy'],
                                        Decision_Tree_list[i][0]['precision'], Decision_Tree_list[i][0]['recall']]


        data[f'Depth {depth} Test'] = [Decision_Tree_list[i][0]['accuracy'],
                                       Decision_Tree_list[i][0]['precision'], Decision_Tree_list[i][0]['recall'],
                                       Decision_Tree_list[i][0]['Model']]
        Decision_Tree_list[i][0]['Model'] = f"Decision tree depth {tree_depth_values}"
    return pd.DataFrame(data)


def create_knn_comparison(knn_list, k_values):
    data = {'Metric': ['Accuracy', 'Precision', 'Recall', 'Model']}
    for i, k in enumerate(k_values):
        data[f'K={k} Train'] = [knn_list[i][0]['accuracy'], knn_list[i][0]['precision'],
                                knn_list[i][0]['recall']]
        data[f'K={k} Test'] = [knn_list[i][0]['accuracy'], knn_list[i][0]['precision'],
                               knn_list[i][0]['recall'], knn_list[i][0]['Model']]
        knn_list[i][0]['Model'] = f"KNN: {k_values}"
    return pd.DataFrame(data)


# Run
PATH = r"train.csv"
k_values = [3, 5, 7, 9]
tree_depth_values = [2, 4, 7, 8]
drop_cols = ['id', 'Product ID']
convert = {
    'H': 0,
    'M': 1,
    'L': 2
}

# Steps 1-5: procces data
data = load_csv(PATH)
data = remove_columns(data, drop_cols)
target, data = set_target_and_print(data, 'Machine failure')
data = convert_categorical_to_numeric(convert, data)
data = normalize_data(data)

TEST_RESULTS = []

# Step 6:
full_data_regression_train_measures, full_data_regression_test_measures = train_evaluate(data, target,
                                                                                         "LogisticRegression")
TEST_RESULTS.append(full_data_regression_test_measures)

# Step 7:
# remove the columns: [TWF', 'HDF','PWF', 'OSF', 'RNF']
data = remove_columns(data, ['TWF', 'HDF', 'PWF', 'OSF', 'RNF'])
partial_data_regression_train_measures, partial_data_regression_test_measures = train_evaluate(data, target,
                                                                                               "LogisticRegression")
TEST_RESULTS.append(partial_data_regression_test_measures)

# Step 8,9:
# Run two moduls with different parameters (Decision Tree and Knn)
print("Decision Tree Examples")
Decision_Tree_list = []
for depth in tree_depth_values:
    print(f"\nDecision Tree with max_depth={depth}")
    decision_Tree_train_measures, decision_Tree_test_measures = train_evaluate(data, target, "DecisionTreeClassifier",
                                                                               max_depth=depth)
    Decision_Tree_list.append(decision_Tree_train_measures)
    Decision_Tree_list.append(decision_Tree_test_measures)
    TEST_RESULTS.append(decision_Tree_test_measures)
    # Decision_Tree_list.append(train_evaluate(data, target, "DecisionTreeClassifier", max_depth=depth))

print("\nKNN Examples")
max_knn_accuracy = {'value': 0, 'model': 'KNN model', 'k': 0}



# Step 1 - Load file
def load_csv(path):
    data = pd.read_csv(path)
    return data


# Step 2 - Drop unnecessary columns
def remove_columns(data, drop_cols):
    data = data.drop(columns=drop_cols)
    return data


# Step 3 - Set target value
def set_target_and_print(data, target_col_name):
    target = data[target_col_name]
    target_amount = target.value_counts()
    print(target_amount)
    data = data.drop(columns=[target_col_name])  # Drop target column from features
    return target, data


# Step 4 - Convert categorical to numeric values
def convert_categorical_to_numeric(convert, data):
    data['Type'] = data['Type'].map(convert)
    # print(data['Type'])
    return data


# Step 5 - Normalize data
def normalize_data(data):
    scaler = MinMaxScaler()
    normalized = scaler.fit_transform(data)  # Return a numpy object
    normalized = pd.DataFrame(normalized, columns=data.columns)  # Convert the numpy object back to pd
    return normalized


# Step 6 - Split data into test and train
def split_train_test(data, target):
    xtrain, xtest, ytrain, ytest = train_test_split(data, target, test_size=0.2, random_state=42)
    return xtrain, xtest, ytrain, ytest


# Step 6 - Train regression model
def train_logistic_regression(xtrain, ytrain, model_name, knn_number=None, max_depth=None):
    if model_name == "LogisticRegression":
        model = LogisticRegression()
    elif model_name == "DecisionTreeClassifier":
        model = DecisionTreeClassifier(max_depth=max_depth)
    elif model_name == "KNeighborsClassifier":
        model = KNeighborsClassifier(n_neighbors=knn_number)

    model.fit(xtrain, ytrain)  # Does it fit different for modle type?
    return model


# Step 6 - print model coefficients
def print_coefficients(model):
    print(str(model.coef_) + "\n\n")


# Step 6 - calc test model evaluation  // added retun
def calc_evaluation(model, xtrain, xtest, ytrain, ytest):
    test_measures = []
    train_measures = []
    # Train evaluation
    print("Train evaluation parameters:")
    y_train_pred = model.predict(xtrain)
    train_accuracy = accuracy_score(ytrain, y_train_pred)
    train_precision = precision_score(ytrain, y_train_pred)
    train_recall = recall_score(ytrain, y_train_pred)
    train_confusion = confusion_matrix(ytrain, y_train_pred)

    # Append the measures to the list
    train_measures.append({
        'accuracy': train_accuracy,
        'precision': train_precision,
        'recall': train_recall,
        'confusion_matrix': train_confusion
    })

    print(f"train_accuracy:\t{train_accuracy}")
    print(f"train_precision:\t{train_precision}")
    print(f"train_recall:\t{train_recall}")
    print(f"train_confusion:\n{train_confusion}\n")

    # Test evaluation
    print("Test evaluation parameters:")
    y_test_pred = model.predict(xtest)
    test_accuracy = accuracy_score(ytest, y_test_pred)
    test_precision = precision_score(ytest, y_test_pred)
    test_recall = recall_score(ytest, y_test_pred)
    test_confusion = confusion_matrix(ytest, y_test_pred)

    test_measures.append({
        'accuracy': test_accuracy,
        'precision': test_precision,
        'recall': test_recall,
        'confusion_matrix': test_confusion
    })

    print(f"test_accuracy:\t{test_accuracy}")
    print(f"test_precision:\t{test_precision}")
    print(f"test_recall:\t{test_recall}")
    print(f"test_confusion:\n{test_confusion}\n")

    return train_measures, test_measures


# Ben: added return here too
def train_evaluate(data, target, model_type, knn_number=None, max_depth=None):
    xtrain, xtest, ytrain, ytest = split_train_test(data, target)
    model = train_logistic_regression(xtrain, ytrain, model_type, knn_number, max_depth)
    if model_type == "LogisticRegression":
        print_coefficients(model)
    # return values of clac_evaluation
    return calc_evaluation(model, xtrain, xtest, ytrain, ytest)


def create_regression_comparison(full_data_regression, partial_data_regression):
    data = {
        'Metric': ['Accuracy', 'Precision', 'Recall'],
        'Full Data Train': [full_data_regression[0][0]['accuracy'], full_data_regression[0][0]['precision'],
                            full_data_regression[0][0]['recall']],
        'Full Data Test': [full_data_regression[1][0]['accuracy'], full_data_regression[1][0]['precision'],
                           full_data_regression[1][0]['recall']],
        'Partial Data Train': [partial_data_regression[0][0]['accuracy'], partial_data_regression[0][0]['precision'],
                               partial_data_regression[0][0]['recall']],
        'Partial Data Test': [partial_data_regression[1][0]['accuracy'], partial_data_regression[1][0]['precision'],
                              partial_data_regression[1][0]['recall']]
    }
    return pd.DataFrame(data)


def create_decision_tree_comparison(Decision_Tree_list, tree_depth_values):
    data = {'Metric': ['Accuracy', 'Precision', 'Recall', 'Model']}
    for i, depth in enumerate(tree_depth_values):
        data[f'Depth {depth} Train'] = [Decision_Tree_list[i][0]['accuracy'],
                                        Decision_Tree_list[i][0]['precision'], Decision_Tree_list[i][0]['recall']]


        data[f'Depth {depth} Test'] = [Decision_Tree_list[i][0]['accuracy'],
                                       Decision_Tree_list[i][0]['precision'], Decision_Tree_list[i][0]['recall'],
                                       Decision_Tree_list[i][0]['Model']]
        Decision_Tree_list[i][0]['Model'] = f"Decision tree depth {tree_depth_values}"
    return pd.DataFrame(data)


def create_knn_comparison(knn_list, k_values):
    data = {'Metric': ['Accuracy', 'Precision', 'Recall', 'Model']}
    for i, k in enumerate(k_values):
        data[f'K={k} Train'] = [knn_list[i][0]['accuracy'], knn_list[i][0]['precision'],
                                knn_list[i][0]['recall']]
        data[f'K={k} Test'] = [knn_list[i][0]['accuracy'], knn_list[i][0]['precision'],
                               knn_list[i][0]['recall'], knn_list[i][0]['Model']]
        knn_list[i][0]['Model'] = f"KNN: {k_values}"
    return pd.DataFrame(data)



# Run
PATH = r"train.csv"
k_values = [3, 5, 7, 9]
tree_depth_values = [2, 4, 6, 8]
drop_cols = ['id', 'Product ID']
convert = {
    'H': 0,
    'M': 1,
    'L': 2
}

# Steps 1-5: procces data
data = load_csv(PATH)
data = remove_columns(data, drop_cols)
target, data = set_target_and_print(data, 'Machine failure')
data = convert_categorical_to_numeric(convert, data)
data = normalize_data(data)

TEST_RESULTS = []

# Step 6:
full_data_regression_train_measures, full_data_regression_test_measures = train_evaluate(data, target,
                                                                                         "LogisticRegression")
TEST_RESULTS.append(full_data_regression_test_measures)

# Step 7:
# remove the columns: [TWF', 'HDF','PWF', 'OSF', 'RNF']
data = remove_columns(data, ['TWF', 'HDF', 'PWF', 'OSF', 'RNF'])
partial_data_regression_train_measures, partial_data_regression_test_measures = train_evaluate(data, target,
                                                                                               "LogisticRegression")
TEST_RESULTS.append(partial_data_regression_test_measures)

if partial_data_regression_test_measures[0]['accuracy'] > full_data_regression_test_measures[0]['accuracy']:
    max_regression_accuracy = {'value': partial_data_regression_test_measures[0]['accuracy'], 'model': 'Regression model', 'attribute': 'partial'}
else:
    max_regression_accuracy = {'value': full_data_regression_test_measures[0]['accuracy'], 'model': 'Regression model', 'attribute': 'full'}

if partial_data_regression_test_measures[0]['precision'] > full_data_regression_test_measures[0]['precision']:
    max_regression_precision = {'value': partial_data_regression_test_measures[0]['precision'], 'model': 'Regression model', 'attribute': 'partial'}
else:
    max_regression_precision = {'value': full_data_regression_test_measures[0]['precision'], 'model': 'Regression model', 'attribute': 'full'}

if partial_data_regression_test_measures[0]['recall'] > full_data_regression_test_measures[0]['recall']:
    max_regression_recall = {'value': partial_data_regression_test_measures[0]['recall'], 'model': 'Regression model', 'attribute': 'partial'}
else:
    max_regression_recall = {'value': full_data_regression_test_measures[0]['recall'], 'model': 'Regression model', 'attribute': 'full'}

print(max_regression_accuracy)
print(max_regression_precision)
print(max_regression_recall)

# Step 8,9:
# Run two moduls with different parameters (Decision Tree and Knn)
print("Decision Tree Examples")
# All max variables reffer to the test results
max_tree_accuracy = {'value': 0, 'model': 'DecisionTree model', 'attribute': 0}
max_tree_precision = {'value': 0, 'model': 'DecisionTree model', 'attribute': 0}
max_tree_recall = {'value': 0, 'model': 'DecisionTree model', 'attribute': 0}

Decision_Tree_list = []
for depth in tree_depth_values:
    print(f"\nDecision Tree with max_depth={depth}")
    decision_Tree_train_measures, decision_Tree_test_measures = train_evaluate(data, target, "DecisionTreeClassifier",
                                                                               max_depth=depth)
    Decision_Tree_list.append(decision_Tree_train_measures)
    Decision_Tree_list.append(decision_Tree_test_measures)
    TEST_RESULTS.append(decision_Tree_test_measures)
    # Decision_Tree_list.append(train_evaluate(data, target, "DecisionTreeClassifier", max_depth=depth))

    # Save the best mesurments 
    if decision_Tree_test_measures[0]['accuracy'] > max_tree_accuracy['value']:
        max_tree_accuracy['value'] = decision_Tree_test_measures[0]['accuracy']
        max_tree_accuracy['depth'] = depth
    
    if decision_Tree_test_measures[0]['precision'] > max_tree_precision['value']:
        max_tree_precision['value'] = decision_Tree_test_measures[0]['precision']
        max_tree_precision['depth'] = depth

    if decision_Tree_test_measures[0]['recall'] > max_tree_recall['value']:
        max_tree_recall['value'] = decision_Tree_test_measures[0]['recall']
        max_tree_recall['depth'] = depth    

print(max_tree_accuracy)
print(max_tree_precision)
print(max_tree_recall)

print("\nKNN Examples")
# All max variables reffer to the test results
max_knn_accuracy = {'value': 0, 'model': 'KNN model', 'attribute': 0}
max_knn_precision = {'value': 0, 'model': 'KNN model', 'attribute': 0}
max_knn_recall = {'value': 0, 'model': 'KNN model', 'attribute': 0}

knn_list = []
for k in k_values:
    print(f"\nKNN with n_neighbors={k}")
    knn_train_measures, knn_test_measures = train_evaluate(data, target, "KNeighborsClassifier", k)
    knn_list.append(knn_train_measures)
    knn_list.append(knn_test_measures)
    TEST_RESULTS.append(knn_test_measures)

    # Save the best mesurments 
    if knn_test_measures[0]['accuracy'] > max_knn_accuracy['value']:
        max_knn_accuracy['value'] = knn_test_measures[0]['accuracy']
        max_knn_accuracy['k'] = k
    
    if knn_test_measures[0]['precision'] > max_knn_precision['value']:
        max_knn_precision['value'] = knn_test_measures[0]['precision']
        max_knn_precision['k'] = k

    if knn_test_measures[0]['recall'] > max_knn_recall['value']:
        max_knn_recall['value'] = knn_test_measures[0]['recall']
        max_knn_recall['k'] = k    


print(max_knn_accuracy)
print(max_knn_precision)
print(max_knn_recall)

# Add matrix to each one

best_accuracy = []
best_accuracy.append(max_knn_accuracy)
best_accuracy.append(max_tree_accuracy)
best_accuracy.append(max_regression_accuracy)
best_accuracy = sorted(best_accuracy, key=lambda x: x['value'], reverse=True)

print(f"Best accuracy: {best_accuracy[0]}")


best_precision = []
best_precision.append(max_knn_precision)
best_precision.append(max_tree_precision)
best_precision.append(max_regression_precision)
best_precision = sorted(best_precision, key=lambda x: x['value'], reverse=True)

print(f"Best precision: {best_precision[0]}")


best_recall = []
best_recall.append(max_knn_recall)
best_recall.append(max_tree_recall)
best_recall.append(max_regression_recall)
best_recall = sorted(best_recall, key=lambda x: x['value'], reverse=True)

print(f"Best recall: {best_recall[0]}")



# Create the DataFrames
df_regression = create_regression_comparison((full_data_regression_train_measures, full_data_regression_test_measures),
                                             (partial_data_regression_train_measures, partial_data_regression_test_measures))


df_decision_tree = create_decision_tree_comparison(Decision_Tree_list, tree_depth_values)
df_knn = create_knn_comparison(knn_list, k_values)

# Save to CSV files

# Step 10:
df_combined = pd.concat([df_regression, df_decision_tree, df_knn], ignore_index=True)
df_combined.to_csv('combined_data.csv', index=False)
 

# Create the DataFrames
df_regression = create_regression_comparison((full_data_regression_train_measures, full_data_regression_test_measures),
                                             (partial_data_regression_train_measures, partial_data_regression_test_measures))


df_decision_tree = create_decision_tree_comparison(Decision_Tree_list, tree_depth_values)
df_knn = create_knn_comparison(knn_list, k_values)

# Save to CSV files

# Step 10:
df_combined = pd.concat([df_regression, df_decision_tree, df_knn], ignore_index=True)
df_combined.to_csv('combined_data.csv', index=False)


# Step 11:








# TODO check the code and outputs + return opimal moduls and thier confusion matrix's