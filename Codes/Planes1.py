#Iteration 1: manual selection of hyperparameters

#This dataset will use a classification technique

#Make sure to load the required packages from the script: "Packages.py"

#Gotta load the data first

#The data is split into train and test data already, so let's load both in

train_data = pd.read_csv("/share/ESCI446/Project_Datasets/Flight_Delays/train.csv", delimiter = ",")
test_data = pd.read_csv("/share/ESCI446/Project_Datasets/Flight_Delays/test.csv", delimiter = ",")


#__________________________________________________________________________________________________________________
#Next, drop the non-numeric values in the dataset

numeric_train_data = train_data.drop(columns = ["CARRIER_NAME", "PREVIOUS_AIRPORT", "DEP_TIME_BLK", "DEPARTING_AIRPORT",])


#__________________________________________________________________________________________________________________
#Want to understand the distribution of the target variable ("DEP_DEL15")

#Can make a histogram to visualize this
#plt.hist(numeric_train_data["DEP_DEL15"], bins = 50, color = "darkorange", edgecolor = "black")
#plt.xlabel("Delays")
#plt.ylabel("Count")
#plt.title("Distribution of Delays")


#Can also examine the number of delays vs. the number of no delays in the dataset
#print(numeric_train_data["DEP_DEL15"].value_counts(normalize = True) * 100)


#Furthermore, we can visualize the correlations with each variable
#correlations = numeric_train_data.corr()["DEP_DEL15"].drop("DEP_DEL15").sort_values()
#correlations.plot(kind = "barh", color = "darkorange", edgecolor = "black")
#plt.xlabel("Pearson correlation for flight delays")
#plt.title("Feature Correlations for flight delays")
#plt.axvline(0, color = "black")

#__________________________________________________________________________________________________________________
#Now define the training data and test data
x_values = numeric_train_data.drop(columns = ["DEP_DEL15"])
y_values = numeric_train_data["DEP_DEL15"]

x_train, x_test, y_train, y_test = train_test_split(x_values, y_values, test_size = 0.20, random_state = 7)

#Build the Pipeline
#The hyperparameters for this pipeline will be specified first and then later computed using Grid Search
#So,
    #The tree max depth is going to be 4 (i.e., the tree depth can be no greater than 4 - limits the overfitting)

model_tree = Pipeline(steps = [("tree", DecisionTreeClassifier(max_depth = 4))])

#__________________________________________________________________________________________________________________
#Then, can train the model with .fit()

model_tree.fit(x_train, y_train)

#__________________________________________________________________________________________________________________
#Now can interpret the tree 

feature_names = list(x_train.columns.to_numpy())
text_tree = export_text(model_tree["tree"], feature_names = feature_names)
print(text_tree)

fig, ax = plt.subplots(figsize = (10, 8))

plot_tree(model_tree["tree"], feature_names = x_train.columns, class_names = ["No Delay", "Delay"], ax = ax, fontsize = 2)

y_predict_tree = model_tree.predict(x_test)

#__________________________________________________________________________________________________________________
# Now make the confusion matrix to evaluate the performance

def show_confusion_matrix(test, predict, title = "Confusion Matrix", normalize = "all", labels = ["No Delay", "Delay"], 
                          figsize = (5, 4)):
    cm = confusion_matrix(test, predict, normalize = normalize)
    disp = ConfusionMatrixDisplay(confusion_matrix = cm, display_labels = labels)
    
    fig, ax = plt.subplots(figsize = figsize)
    disp.plot(cmap = "Oranges", ax = ax, values_format = ".1%")
    
    ax.set_title(title)
    plt.tight_layout()  
    plt.show()
    
    d, b, c, a = cm.flatten()
    return a, b, c, d

tp, fp, fn, tn = show_confusion_matrix(y_test, y_predict_tree, title = "Iteration 1")

#__________________________________________________________________________________________________________________
# Let's make the ROC curve to see how it did

from sklearn.metrics import RocCurveDisplay

disp = RocCurveDisplay.from_estimator(model_tree, x_test, y_test, pos_label = 1)
disp.line_.set_color("darkorange")

plt.plot([0, 1], [0, 1], color = "black")
plt.title("Iteration 1: ROC Curve")
plt.legend()
plt.grid(True)
plt.show()

#__________________________________________________________________________________________________________________
#Print the recall, precision, and F1 scores

print(f"Precision: {precision_score(y_test, y_predict_tree):.4f}")
print(f"Recall:    {recall_score(y_test, y_predict_tree):.4f}")
print(f"F1-Score:  {f1_score(y_test, y_predict_tree):.4f}")
