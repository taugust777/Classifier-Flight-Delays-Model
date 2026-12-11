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

From this, we see that the segment number has the greatest correlation, followed by the precipitation, wind speed, and snow variables.  The historical variables also show higher correlations.  Variables that show negative correlations include the month and the ground service variable. 

## Scoring the Model

The model will be scored on the following four metrics:
1. ROC-AUC score (shows the true positive rate (y-axis) vs. the false positive rate (x-axis))
2. Precision score (out of every flight the model predicted as a delay, what percentage were delayed)
3. Recall score (out of all the flights that were delayed, what percentage did the model catch​)
4. F1 score (combined measure of the recall and precision score​)

A higher precision rate means fewer false alarms, while a lower precision score means a higher false alarm rate (flags on-time flights as delayed).  A higher recall score means the model is catching a higher share of real delays, while a lower recall score means the model fails to catch more missed delays.  A lower F1 score means poor balance between the precision and recall (either too many false alarms or too many missed delays), while a higher F1 score means there is a strong overall balance between the two​.  A lower AUC-ROC score means the model struggles to tell delayed and on-time flights apart, while a higher AUC-ROC score means cleaner separation across the two decision thresholds.  The goal here is to maximize the F1 score and AUC-ROC score by balancing precision and recall so that the model reliably separates delayed flights from on-time flights.

![Scoring metrics](/Figures/Scoring.png)

## Iteration 1






