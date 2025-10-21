# Names: Yoav Kivity, Ben Levintan
# ID: 206745531, 318181831

import csv
import math

def read_csv(csv_path):
    data = []
    # reads data from csv file
    with open(csv_path, 'r') as file:
        csv_reader = csv.reader(file)
        for i, row in enumerate(csv_reader):
            if i == 0:  # Skip the first row
                continue
            data.append([float(x) for x in row])
    return data

def normalize_data(train_data, test_data):
    num_features = len(train_data[0]) - 1  # Exclude the class column
    min_values = [min(col) for col in zip(*[row[:num_features] for row in train_data])]
    max_values = [max(col) for col in zip(*[row[:num_features] for row in train_data])]
    
    normalized_train = []
    for row in train_data:
        normalized_row = [(row[i] - min_values[i]) / (max_values[i] - min_values[i]) if max_values[i] != min_values[i] else 0 for i in range(num_features)]
        normalized_row.append(row[-1])  # Add the class label without normalizing
        normalized_train.append(normalized_row)
    
    normalized_test = []
    for row in test_data:
        normalized_row = []
        for i in range(num_features):
            if max_values[i] != min_values[i]:
                value = (row[i] - min_values[i]) / (max_values[i] - min_values[i])
                normalized_row.append(max(0, min(1, value)))  # Clamp values to [0, 1]
            else:
                normalized_row.append(0)
        normalized_test.append(normalized_row)
    
    return normalized_train, normalized_test

def euclidean_distance(point1, point2):
    return math.sqrt(sum((a - b) ** 2 for a, b in zip(point1[:-1], point2)))

def kNN_predict(train_set_path, test_set_path, k=5):
    train_data = read_csv(train_set_path)
    test_data = read_csv(test_set_path)
    
    normalized_train, normalized_test = normalize_data(train_data, test_data)
    
    predictions = []
    for idx, test_point in enumerate(normalized_test):
        distances = [(euclidean_distance(test_point, train_point), train_point[-1]) 
                     for train_point in normalized_train]
        distances.sort(key=lambda x: x[0])
        k_nearest = distances[:k]
        positive_count = sum(1 for _, label in k_nearest if label == 1)
        probability = positive_count / k
        predictions.append(probability)
    
    return predictions

# Main function
def main():
    train_path = "train_set.csv"
    test_path = "test_set.csv"
    k = 5
    
    predictions = kNN_predict(train_path, test_path, k)
    
    print("Predictions for the test instances:")
    for i, prob in enumerate(predictions, 1):
        print(f"{i}: {prob:.1f}")

if __name__ == "__main__":
    main()