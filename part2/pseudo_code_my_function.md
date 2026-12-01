# Pseudocode

*Overall idea:* 

To create a function that can receive: 

1. An undefined number of quantities for which to draw N random samples based on a - for each quantity - specified statistical distribution, with appropriate values. 
2. An rng that can be used to draw the samples
3. The math. function for which to input the drawn samples
4. Number of samples to draw

*Idea for structure:*

1. Define input that includes, statistical distribution and parameters like this of sorts:   
[("statistical distribution", parameters...),("stat dist 2", params...),...]
2. Define function that does the following  
    1. Unpack "input" and draw samples  
    2. Append to list of all samples  
    3. Use samples in math. function
    4. Find mean and std. var. of result from above