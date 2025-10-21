# Names: Yoav Kivity, Ben Levintan
# ID: 206745531, 318181831

import csv


def kNN_predict(train_set_path, test_set_path, k=5):
    distance_classification_dict = {}

    # save list of train, test data
    train = (read_csv(train_set_path))
    train, min_values, max_values = normalize_train_data(train)

    test = (read_csv(test_set_path))
    test = normalize_test_data(test, min_values, max_values)

    # run kNN for k=5 points
    for test_point in range(13):   # k is the number of neighbors we compare the distance to
        distance_classification_dict = calc_euclidian_distance(train, test[test_point])
        for item in distance_classification_dict.items():
            print(item)
        print(str(calc_probability(distance_classification_dict, k)) + "\n\n")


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

def normalize_train_data(data):
    # number of columns exclude the classification
    num_columns = 13

    # set min,max values to first
    min_values = data[0][:num_columns]
    max_values = data[0][:num_columns]

    # find min, max values
    for row in data:
        for col in range(num_columns):
            if row[col] < min_values[col]:
                min_values[col] = row[col]
            if row[col] > max_values[col]:
                max_values[col] = row[col]

    # rescale the value
    for row in data:
        for col in range(num_columns):
            row[col] = (row[col] - min_values[col]) / (max_values[col] - min_values[col])

    return data, min_values, max_values

def normalize_test_data(data, min_values, max_values):
    number_of_cols = len(data[0])

    # rescale the value
    for row in data:
        for col in range(number_of_cols):
            row[col] = (row[col] - min_values[col]) / (max_values[col] - min_values[col])

            if row[col] > 1:
                row[col] = 1

            elif row[col] < 0:
                row[col] = 0

    return data

def calc_euclidian_distance(train_features, point_test_features):
    distance_dict = {}

    # iterate over each row (point) in list
    for point in range(len(point_test_features)):
        distance = 0
        # iterate over each feature in point
        for feature in range(len(point_test_features)):
            # calc distance
            distance += (train_features[point][feature] - point_test_features[feature]) ** 2
        distance = distance ** 0.5

        # add data to dictionary without run overs
        if distance in distance_dict:
            distance_dict[distance].append(train_features[point][-1])
        else:
            distance_dict[distance] = train_features[point][-1]

    # sorted short-long distances
    distance_dict = dict(sorted(distance_dict.items()))

    return distance_dict

def calc_probability(distance_dict, k):
    # count "0", "1" predictions in prediction
    prediction = [0, 0]
    cnt = 0
    # count classifications (0, 1):
    for distance, classification in distance_dict.items():
        if cnt == k:
            break

        if classification == 0:
            prediction[0] = prediction[0] + 1
        else:
            prediction[1] = prediction[1] + 1
        cnt = cnt + 1

    # covert counters into probabilities
    prediction[0] = prediction[0] / k
    prediction[1] = prediction[1] / k

    # only "1" probability asked for
    return prediction[1]


kNN_predict(r"train_set.csv", r"test_set.csv")