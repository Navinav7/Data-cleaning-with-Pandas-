#!/usr/bin/env python
# coding: utf-8

# In[ ]:


# -*- coding: utf-8 -*-

#%% Libraries
#import pandas as pd
#import matplotlib.pyplot as plt
#import numpy as np


#%% Importing Data
#flights_data = pd.read_csv('flights.csv')
#flights_data.head(10) 
#weather_data_pd = pd.read_csv('weather.csv')
#weather_data_np = weather_data_pd.to_numpy()
#%% Pandas Data Filtering/Sorting Question Answering
#use flights_data
#Question 1 How many flights were there from JFK to SLC? Int
q_1

#Question 2 How many airlines fly to SLC? Should be int
q_2
#Question 3 What is the average arrival delay for flights to RDU? float
q_3
#Question 4 What proportion of flights to SEA come from the two NYC airports (LGA and JFK)?  float
q_4 
#Question 5 Which date has the largest average depature delay? Pd slice with date and float
#please make date a column. Preferred format is 2013/1/1 (y/m/d)
q_5 
#Question 6 Which date has the largest average arrival delay? pd slice with date and float
q_6 
#Question 7 Which flight departing LGA or JFK in 2013 flew the fastest? pd slice with tailnumber and speed
#speed = distance/airtime
q_7
#Question 8 Replace all nans in the weather pd dataframe with 0s. Pd with no nans
q_8 
#%% Numpy Data Filtering/Sorting Question Answering
#Use weather_data_np
#Question 9 How many observations were made in Feburary? Int
q_9 
#Question 10 What was the mean for humidity in February? Float
q_10
#Question 11 What was the std for humidity in February? Float
q_11


# In[28]:


import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
flights_data =pd.read_csv( "C:/Users/navir/OneDrive/Desktop/Python/flights.csv")
flights_data.head(10) 
weather_data_pd = pd.read_csv("C:/Users/navir/OneDrive/Desktop/Python/weather.csv")
weather_data_np = weather_data_pd.to_numpy()


# In[29]:


#Q1.
jfk_to_slc = flights_data[(flights_data['origin'] == 'JFK') & (flights_data['dest'] == 'SLC')] #Filtering to only include flights from jfk to slc 
num_flights = len(jfk_to_slc) # created a new variable to count the number of flights 
print(num_flights)


# In[30]:


#Q2.
# Get unique airlines that have SLC as destination
airlines_to_slc = flights_data[flights_data['dest'] == 'SLC']['carrier'].unique()

# Count the number of unique airlines
num_airlines = len(airlines_to_slc)

print(num_airlines)


# In[31]:


#Q3.
# Filter flights with destination RDU
rdu_flights = flights_data[flights_data['dest'] == 'RDU']
# Calculate average arrival delay
avg_arr_delay = rdu_flights['arr_delay'].mean()
print(avg_arr_delay)


# In[32]:


#Q4.
# Flights to SEA
sea_flights = flights_data[flights_data['dest'] == 'SEA']

# Total flights to SEA
total_to_sea = len(sea_flights)

#Flights from LGA or JFK to SEA
nyc_origins = sea_flights[sea_flights['origin'].isin(['LGA', 'JFK'])]
nyc_to_sea = len(nyc_origins)

# Proportion
proportion = nyc_to_sea / total_to_sea

# As a nicely-rounded float
proportion_float = round(proportion, 4)

print(f"Proportion of SEA flights from LGA+JFK: {proportion_float}")


# In[40]:


#Q5.
# Create date column in '2013/1/1' format
flights_data['date'] = flights_data['year'].astype(str) + '/' + \
                       flights_data['month'].astype(str) + '/' + \
                       flights_data['day'].astype(str)
# Compute average dep_delay per date
avg_delay_by_date = flights_data.groupby('date')['dep_delay'].mean()
#Find the date with maximum average delay
max_delay_date = avg_delay_by_date.idxmax()
max_delay_value = avg_delay_by_date.max()
#Return as a clean Pandas Series slice
result = pd.Series({
    'date': max_delay_date,
    'avg_delay': round(max_delay_value, 2)})

print(result)


# In[33]:


#Q6. 
#Create date column in '2013/1/1' format
flights_data['date'] = flights_data['year'].astype(str) + '/' + \
                       flights_data['month'].astype(str) + '/' + \
                       flights_data['day'].astype(str)
#Compute average arrival delay per date
avg_arr_delay_by_date = flights_data.groupby('date')['arr_delay'].mean()
#Find the date with maximum average arrival delay
max_arr_delay_date = avg_arr_delay_by_date.idxmax()
max_arr_delay_value = avg_arr_delay_by_date.max()
#Return as a clean Pandas Series slice
result = pd.Series({
    'date': max_arr_delay_date,
    'avg_arr_delay': round(max_arr_delay_value, 2)
})

print(result)


# In[34]:


#Q7.
#Filter: LGA or JFK origin, 2013, valid airtime
nyc_flights = flights_data[
    flights_data['origin'].isin(['LGA', 'JFK']) &
    (flights_data['year'] == 2013) &
    (flights_data['air_time'] > 0)  # avoid division by zero
].copy()
# Compute speed in mph: distance / (air_time in hours)
nyc_flights['speed'] = nyc_flights['distance'] / (nyc_flights['air_time'] / 60.0)
#Find the fastest flight
fastest_idx = nyc_flights['speed'].idxmax()
fastest_flight = nyc_flights.loc[fastest_idx]
#Return as clean Pandas Series slice
result = pd.Series({
    'tailnum': fastest_flight['tailnum'],
    'speed': round(fastest_flight['speed'], 2)
})

print(result) 


# In[35]:


#Q8.
# Replace all NaNs with 0 in the weather DataFrame
weather_clean = weather_data_pd.fillna(0)

# Verify there are no NaNs left
assert weather_clean.isna().sum().sum() == 0, "NaNs still present!"

print("All NaNs replaced with 0. Shape:", weather_clean.shape)
print("\nFirst 5 rows of cleaned weather data:")
display(weather_clean.head())


# In[36]:


print("Columns in weather_data_pd:")
print(weather_data_pd.columns.tolist())


# In[37]:


#Q9.
#Clean only numeric columns (NOT month/year/day/origin)
numeric_cols = ['temp', 'dewp', 'humid', 'wind_dir', 'wind_speed',
                'wind_gust', 'precip', 'pressure', 'visib']

weather_clean = weather_data_pd.copy()
weather_clean[numeric_cols] = weather_clean[numeric_cols].fillna(0)
#Convert to NumPy
weather_data_np = weather_clean.to_numpy()


#Count February: month is column index 3
february_count = int((weather_data_np[:, 3] == 2).sum())

print(f"Number of observations in February: {february_count}")



# In[38]:


#Q10.
#Mean humidity in February (month == 2)
february_humidity_mean = weather_data_pd[weather_data_pd['month'] == 2]['humid'].mean()
#Round to 2 decimal places
february_humidity_mean = round(february_humidity_mean, 2)
print(f"Mean humidity in February: {february_humidity_mean}")


# In[39]:


#Q11.
#Standard deviation of humidity in February
february_humidity_std = weather_data_pd[weather_data_pd['month'] == 2]['humid'].std()
#Round to 2 decimal places
february_humidity_std = round(february_humidity_std, 2)
print(f"Standard deviation of humidity in February: {february_humidity_std}")

