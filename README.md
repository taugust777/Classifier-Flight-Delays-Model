## Overview

The code in this repository is for training a decision tree classifier model to predict flight delays.  The scripts are organized based on each iteration run.  The analysis will be organized in the following manner:
-	First, look at the variables and run EDA
-	Train the model: Decision tree family (with six iterations)
1. Iteration 1: manual selection of hyperparameters (Planes1.py)
2. Iteration 2: use class weight = balanced (Planes2.py)
3. Iteration 3: use Grid Search to identify the best hyperparameters for the decision tree (Planes3.py)
4. Iteration 4: shift the class weight parameter to account for the skewed delay vs. no-delay attributes (Planes4.py)
5. Iteration 5: apply the random forest with 100 trees (Planes5.py)
6. Iteration 6: perform Grid Search to identify the best hyperparameters for the random forest (Planes6.py)

## Variables and EDA

For this model, flight delays will be examined.  This will require the use of a classification model.  The variables in this dataset are:
1.	MONTH
2.	DAY_OF_WEEK
3.	DEPARTING_AIRPORT (where the plane is leaving)
4.	PREVIOUS_AIRPORT (airport coming from)
5.	CARRIER_NAME (name of the airline carrier)
6.	DEP_DEL15 (binary yes/no variable as to whether there was at least a 15-minute delay)
7.	DEP_TIMR_BLK (the distance group to be flown by the departing aircraft)
8.	DISTANCE_GROUP (the distance group to be flown by the departing aircraft)
9.	SEGMENT_NUMBER (The segment that this tail number is on for the day)
10.	CONCURRENT_FLIGHTS (Concurrent flights leaving from the airport in the same departure block)
11.	NUMBER_OF_SEATS (Number of seats on the aircraft)
12.	AIRPORT_FLIGHTS_MONTH (Avg Airport Flights per Month)
13.	AIRLINE_FLIGHTS_MONTH (Avg Airline Flights per Month)
14.	AIRLINE_AIRPORT_FLIGHTS_MONTH (Avg Flights per month for Airline AND Airport)
15.	AVG_MONTHLY_PASS_AIRPORT (Avg Passengers for the departing airport for the month)
16.	AVG_MONTHLY_PASS_AIRLINE (Avg Passengers for airline for month)
17.	FLT_ATTENDANTS_PER_PASS (Flight attendants per passenger for airline)
18.	GROUND_SERV_PER_PASS (Ground service employees (service desk) per passenger for airline)
19.	PLANE_AGE (Age of departing aircraft)
20.	LATITUDE (latitude of departing airport)
21.	LONGITUDE (longitude of departing airport)
22.	PRCP (Inches of precipitation for day)
23.	SNOW (Inches of snowfall for day)
24.	SNWD (Inches of snow on ground for day)
25.	TMAX (Max temperature for day)
26.	AWND (Max wind speed for day)
27.	CARRIER_HISTORICAL (Mean carrier delay by month)
28.	DEP_AIRPORT_HIST (Mean departing airport delay by month)
29.	DAY_HISTORICAL (Mean day of week delay by month)
30.	DEP_BLOCK_HIST (Mean departure block delay by month)

The target variable we are interested in is DEP_DEL15, which is a binary variable that states yes or no as to whether or not there was a flight delay of at least 15 minutes.  This DEP_DEL15 variable will be our “y.” Furthermore, we will drop the non-numeric feature variables (the “x” variables).  The four that we drop are CARRIER_NAME, PREVIOUS_AIRPORT, DEPARTING_AIRPORT, and DEP_TIME_BLK.  Upon performing the EDA, we have the following distribution for the DEP_DEL15 variable.  It is a binary variable, which means that a zero corresponds to no delay and a 1 corresponds to a delay:

![Distribution of flight delays](/Figures/EDA_Distributions.png)

Examining the number of instances for a delay or no delay, it is found that 81 percent of the time there is no delay, while 19 percent of the time there is a delay.  Careful consideration will need to be taken when training the model, as we need to make sure that the model won’t just keep defaulting to no delay because the distribution is so heavily weighted towards no delay.  Correlations for each variable in relation to the DEL_DEP15 variable (the target) are shown below:

![Correlations of varibales in the flight dataset](/Figures/EDA_Correlations.png)

From this, we see that the segment number has the greatest correlation among non-historical variables, followed by the precipitation, wind speed, and snow variables.  The historical variables also show higher correlations.  Variables that show negative correlations include the month and the ground service variable. 

## Scoring the Model

The model will be scored on the following four metrics:
1. ROC-AUC score (shows the true positive rate (y-axis) vs. the false positive rate (x-axis))
2. Precision score (out of every flight the model predicted as a delay, what percentage were delayed)
3. Recall score (out of all the flights that were delayed, what percentage did the model catch​)
4. F1 score (combined measure of the recall and precision score​)

A higher precision rate means fewer false alarms, while a lower precision score means a higher false alarm rate (flags on-time flights as delayed).  A higher recall score means the model is catching a higher share of real delays, while a lower recall score means the model fails to catch more missed delays.  A lower F1 score means poor balance between the precision and recall (either too many false alarms or too many missed delays), while a higher F1 score means there is a strong overall balance between the two​.  A lower AUC-ROC score means the model struggles to tell delayed and on-time flights apart, while a higher AUC-ROC score means cleaner separation across the two decision thresholds.  The goal here is to maximize the F1 score and AUC-ROC score by balancing precision and recall so that the model reliably separates delayed flights from on-time flights.

![Scoring metrics](/Figures/Scoring.png)

## Iteration 1

The first model iteration that will be run is a decision tree model where hyperparameters are manually selected (in this case, the tree's max depth is chosen to be 4).  We will also not provide it with any information about the underlying characteristics of the dataset.  

![Iteration 1](/Figures/Iteration1.png)

Results for iteration 1 show that the model essentially picks no delay every time.  The model realizes that if it picks no delay every time, it will actually perform pretty well due to the fact that the original dataset is skewed towards having more no-delay cases than delay cases.  The confusion matrix shows that the model predicts no delay nearly 100 percent of the time.  Since the dataset contains cases where no delay occurs 81 percent of the time, the model realizes it can perform well as long as it guesses no delay every time.  However, for the cases where there is a delay, it misses 19 percent of the time.  Since the goal is to develop a model that predicts flight delays as accurately as possible, this is not ideal.  

## Iteration 2

For iteration 2, the same manually selected hyperparameter will be assumed; that is, the tree max depth is still 4.  Only now, since iteration 1 just assumed no delay practically every time, we will tell the model to weigh the binary classifications evenly by applying: class_weight = “balanced.”  This will essentially punish the model every time it misses a delay, giving it some incentive to predict a delay.  

![Iteration 2](/Figures/Iteration2.png)

There is a noticeable difference in the iteration 2 confusion matrix.  The model is now attempting to assign delays.  The model predicts no delay about 54 percent of the time, while the other 46 percent of the time it is predicting a delay.  The model is correctly predicting no delay when there is no delay roughly 47 percent of the time.  Furthermore, it is accurately predicting a delay when a delay occurs about 12 percent of the time.  It is greatly overpredicting a delay, however.  It predicts a delay 34 percent of the time when no delay occurs.  This will be a main area of improvement in the future iterations.  The ROC curve AUC value remains at 0.66, which is expected as we did not add any new predictive information in this iteration, we just simply told the model to stop predicting no delay all the time.  Looking at the statistics:
-	Precision: 26.80%
-	Recall: 64.95%
-	F1: 37.95%

This is noticeably better than the model iteration 1 results.  The precision score of 26.80% indicates that out of all the flights the model predicted as delayed, only 26.80% were actually delayed.  This means the model's false alarm error was about 75 percent.  This is not ideal and will need to be brought down in future iterations.  The recall value of 64.95% indicates that out of all of the flights actually delayed, the model caught 64.95% of those.  This is not inherently bad and is a major improvement from iteration 1.  Finally, the F1 score is a measure of the false alarms and missed real delays.  It combines the precision and recall values together.  Since the precision value was small, this pulls the F1 score down to 37.95%.  Ideally, we want this score to be higher (at least 50%).  To do this, we need to cut the false alarm rate, which would improve the precision value (as long as our recall stays consistent).

## Iteration 3

For iteration 3, we will work to improve the predictive nature of the model itself.  In iteration 2, the main focus was to help the model recognize that picking no delay every time isn’t the goal.  The predictive properties were not altered in any way.  In iteration 3, we will move away from manually selecting the hyperparameters and run a Grid Search to ascertain the best hyperparameters for our model, while retaining our balanced class weight from iteration 2.  The Grid Search works by defining a parameter grid where it lists all combinations to test.  It divides the training data into k folds and runs k models, scores each, and then averages them all.  It then uses the combination with the best average score and tests it on the holdout test set that hasn’t been touched yet.  Our parameter grid is set up so that we still include the balanced class weight, and we also run our Grid Search CV using the F1 scoring technique.  Using the F1 scoring should cut down the false alarm rate, thus improving our precision, and therefore improving the overall F1 score.  This analysis showed that the best max depth hyperparameter is 18 (much different than the 4 that we were using).  Upon training this iteration, the following confusion matrix and ROC diagram were produced:

![Iteration 3](/Figures/Iteration3.png)

Compared to iteration 2, there is noticeable improvement in the false alarm rate (that is, the model predicting a delay when there is no delay).  This false alarm rate drops from 75 percent to 69 percent, which is a noticeable improvement.  In addition, the model also improved in accurately predicting no-delay events when no delay occurs.  Looking at the ROC curve, the AUC value improved to 0.70 (up from 0.66 in iterations 1 and 2).  Looking at the statistics from iteration 3:

-	Precision: 30.04%
-	Recall: 62.78%
-	F1: 40.64%
  
There is noticeable improvement in the precision score (it jumped from about 24 percent to 30 percent).  This is evidenced by the confusion matrix showing improvement in the false alarm rate.  The precision rate stayed consistent (about 60 percent).  This indicates that not much changed in the model's behavior in terms of its prediction when the delay actually happened.  This better precision score improved the F1 score noticeably (40 percent).  Iteration 4 will hope to address further improving this precision score, while also attempting to improve the predictive nature of the model when a delay is actually occurring.

## Iteration 4

In iteration 4, further improvement of the model is sought through adjusting the class weight parameter.  Previously, this would weight the balance 50-50 and then penalize the model should it miss a delay.  Since the data is skewed drastically towards no-delay, we try to shift this class weight parameter (to approximately 47-53).  This, in a sense, dials back the penalty the model receives when missing a delay, which could then serve to improve both precision and recall scores.  Results are shown below:

![Iteration 4](/Figures/Iteration4.png)

Results here do not appear to have a significant impact on the performance of the model.  The ROC-AUC score remained at 0.70.  In addition, minimal improvement in the precision, recall, and F1 score was seen.  It appears that this class weight offers minimal improvement in model performance.  The next step is to incorporate a random forest and combine many decision trees in an attempt to improve the model.

## Iteration 5

In iteration 5, we will now incorporate the random forest.  100 individual decision trees will be utilized while also keeping the hyperparameters and class weight shift at 47–53. Results are shown below:

![Iteration 5](/Figures/Iteration5.png)

Results here are noticeably improved, as the ROC-AUC score exceeds 0.70 (0.72).  Furthermore, the precision score improves to 33.46%, further improving the false alarm rate.  Also, the recall score slightly drops, meaning that the model is identifying approximately 58% of all delays; however, the F1 score jumps to 42.44%, meaning better balance between the precision and recall scores is seen when incorporating the random forest.

## Iteration 6

Finally, in iteration 6, we will build on the random forest and perform a Grid Search on the random forest.  In iteration 5, the previous best hyperparameters from iteration 3 were used; however, the single decision tree hyperparameters may not be representative of the random forest hyperparameters.  Upon performing the Grid Search, we see that the best hyperparameters for the random forest end up being a tree max depth of 24 and the minimum samples per leaf of 25 (much different than the single decision tree).

![Iteration 6](/Figures/Iteration6.png)

Once again, the precision score increases (the false alarm rate drops to about 65 percent, much improved from iteration 1).  Furthermore, the ROC-AUC score jumps to 0.74, while the F1 score reaches about 44%.  This demonstrates that the hyperparameters used in a single decision tree are not representative of the random forest.

## Further Improvements

Some further improvements that could be made to improve the model include:
1. Pearson correlations were used to compute DEP_DEL15 correlations.  This may not be the best method.  Consider employing a different method to identify additional features in the variables
2. Consider different methods of feature engineering
3. For application purposes, test the model on data it has never seen before to examine how it performs

## Acknowledgements

Coding framework courtesy of Dr. Greg Blumberg (Millersville University - ESSC446)



