
USE social_media;
GO

-- 1. Average Daily Social Media Time
SELECT 
    ROUND(AVG(CAST(daily_social_media_time AS FLOAT)), 2) AS avg_daily_social_media_time
FROM social_media;

-- 2. Average Notifications per User
SELECT 
    ROUND(AVG(CAST(number_of_notifications AS FLOAT)), 2) AS avg_notifications_per_user
FROM social_media;

-- 3. High Social Media Exposure Rate (Percentage of users above overall average social media time)
WITH OverallAverage AS (
    SELECT AVG(CAST(daily_social_media_time AS FLOAT)) AS overall_avg_time
    FROM social_media
)
SELECT 
    ROUND(
        (COUNT(CASE WHEN p.daily_social_media_time > a.overall_avg_time THEN 1 END) * 100.0) / COUNT(*), 
        2
    ) AS high_social_media_exposure_rate_pct
FROM social_media p
CROSS JOIN OverallAverage a;

-- 4. Most Used Platform (Platform with the largest user count)
SELECT TOP 1 
    social_platform_preference AS most_used_platform,
    COUNT(*) AS user_count
FROM social_media
GROUP BY social_platform_preference
ORDER BY user_count DESC;

/*Question 1 :How does social media time compare between users with low, medium and high notification exposure?*/
SELECT 
    Notification_Exposure_Level,
    COUNT(*) AS total_users,
    ROUND(AVG(CAST(daily_social_media_time AS FLOAT)), 2) AS avg_daily_social_media_time
FROM social_media
GROUP BY Notification_Exposure_Level
ORDER BY avg_daily_social_media_time DESC;

/*Question 2 :How does preferred platform usage differ across age groups?*/
SELECT 
    Age_Group,
    social_platform_preference,
    COUNT(*) AS total_users
FROM social_media
GROUP BY Age_Group, social_platform_preference
ORDER BY Age_Group, total_users DESC;

/*Question 3 :How does the number of notifications differ between users of different preferred platforms?*/
SELECT 
    social_platform_preference,
    COUNT(*) AS total_users,
    ROUND(AVG(CAST(number_of_notifications AS FLOAT)), 2) AS avg_notifications
FROM social_media
GROUP BY social_platform_preference
ORDER BY avg_notifications DESC;

/*Question 4 :Which job types combine high daily social media time with high notification exposure?*/
SELECT 
    job_type,
    ROUND(AVG(CAST(daily_social_media_time AS FLOAT)), 2) AS avg_daily_social_media_time,
    ROUND(AVG(CAST(number_of_notifications AS FLOAT)), 2) AS avg_notifications
FROM social_media
GROUP BY job_type
ORDER BY avg_daily_social_media_time DESC;

/*Question 5 :How does preferred social media platform vary across job types?*/
SELECT 
    job_type,
    social_platform_preference,
    COUNT(*) AS total_users
FROM social_media
GROUP BY job_type, social_platform_preference
ORDER BY job_type, total_users DESC;


/* Dashboard 02 | Productivity & Work Performance KPI Requirements */

/*KPI 1 :Average Productivity Score*/
SELECT 
    ROUND(AVG(CAST(actual_productivity_score AS FLOAT)), 2) AS avg_productivity_score
FROM social_media;

/*KPI 2 :Average Work Hours*/
SELECT 
    ROUND(AVG(CAST(work_hours_per_day AS FLOAT)), 2) AS avg_work_hours
FROM social_media;

/*KPI 3 :High Productivity Rate (Percentage of users above the overall productivity threshold)*/
WITH AvgProductivity AS (
    SELECT AVG(CAST(actual_productivity_score AS FLOAT)) AS overall_avg
    FROM social_media
)
SELECT 
    ROUND(
        (COUNT(CASE WHEN p.actual_productivity_score > a.overall_avg THEN 1 END) * 100.0) / COUNT(*), 
        2
    ) AS high_productivity_rate
FROM social_media p
CROSS JOIN AvgProductivity a;

/*KPI 4 :Productivity to Workload Ratio (Average productivity divided by average daily work hours)*/
SELECT 
    ROUND(
        AVG(CAST(actual_productivity_score AS FLOAT)) / NULLIF(AVG(CAST(work_hours_per_day AS FLOAT)), 0), 
        2
    ) AS prod_to_workload_ratio
FROM social_media;

/*Question 1 :How does productivity score vary across job types?*/
SELECT 
    job_type,
    COUNT(*) AS total_users,
    ROUND(AVG(CAST(actual_productivity_score AS FLOAT)), 2) AS avg_productivity_score
FROM social_media
GROUP BY job_type
ORDER BY avg_productivity_score DESC;

/*Question 2 :How do work hours and productivity compare across age groups?*/
SELECT 
    Age_Group,
    COUNT(*) AS total_users,
    ROUND(AVG(CAST(work_hours_per_day AS FLOAT)), 2) AS avg_work_hours,
    ROUND(AVG(CAST(actual_productivity_score AS FLOAT)), 2) AS avg_productivity
FROM social_media
GROUP BY Age_Group
ORDER BY Age_Group;

/*Question 3 :How does average daily coffee consumption differ across job types?*/
SELECT 
    job_type,
    COUNT(*) AS total_users,
    ROUND(AVG(CAST(coffee_consumption_per_day AS FLOAT)), 2) AS avg_coffee_cups
FROM social_media
GROUP BY job_type
ORDER BY avg_coffee_cups DESC;

/*Question 4 :How does productivity differ between users with different daily work-hour ranges?*/
SELECT 
    Work_Hours_Range,
    COUNT(*) AS total_users,
    ROUND(AVG(CAST(actual_productivity_score AS FLOAT)), 2) AS avg_productivity_score
FROM social_media
GROUP BY Work_Hours_Range
ORDER BY avg_productivity_score DESC;

/*Question 5 :How does productivity change across different levels of daily social media use?*/
SELECT 
    Social_Media_Level,
    COUNT(*) AS total_users,
    ROUND(AVG(CAST(actual_productivity_score AS FLOAT)), 2) AS avg_productivity_score
FROM social_media
GROUP BY Social_Media_Level
ORDER BY avg_productivity_score DESC;

/*Question 6 :How do productivity and job satisfaction compare across job types?*/
SELECT 
    job_type,
    COUNT(*) AS total_users,
    ROUND(AVG(CAST(actual_productivity_score AS FLOAT)), 2) AS avg_productivity_score,
    ROUND(AVG(CAST(job_satisfaction_score AS FLOAT)), 2) AS avg_job_satisfaction
FROM social_media
GROUP BY job_type
ORDER BY avg_productivity_score DESC;


/* Dashboard 03 | Wellbeing, Sleep & Burnout KPI Requirements */

/*KPI 1 :Average Sleep Hours */
SELECT 
    ROUND(AVG(CAST(sleep_hours AS FLOAT)), 2) AS avg_sleep_hours
FROM social_media;

/*KPI 2 :Average Stress Level */
SELECT 
    ROUND(AVG(CAST(stress_level AS FLOAT)), 2) AS avg_stress_level
FROM social_media;

/*KPI 3 :Average Burnout Days */
SELECT 
    ROUND(AVG(CAST(days_feeling_burnout_per_month AS FLOAT)), 2) AS avg_burnout_days
FROM social_media;

/*KPI 4 :Average Job Satisfaction */
SELECT 
    ROUND(AVG(CAST(job_satisfaction_score AS FLOAT)), 2) AS avg_job_satisfaction
FROM social_media;

/*Question 1 :How does burnout frequency vary across job types?*/
SELECT 
    job_type,
    COUNT(*) AS total_users,
    ROUND(AVG(CAST(days_feeling_burnout_per_month AS FLOAT)), 2) AS avg_burnout_days
FROM social_media
GROUP BY job_type
ORDER BY avg_burnout_days DESC;

/*Question 2 :How does sleep duration differ across age groups?*/
SELECT 
    Age_Group,
    COUNT(*) AS total_users,
    ROUND(AVG(CAST(sleep_hours AS FLOAT)), 2) AS avg_sleep_hours
FROM social_media
GROUP BY Age_Group
ORDER BY Age_Group;

/*Question 3 :Which job types combine lower sleep duration with higher stress levels?*/
SELECT 
    job_type,
    ROUND(AVG(CAST(sleep_hours AS FLOAT)), 2) AS avg_sleep_hours,
    ROUND(AVG(CAST(stress_level AS FLOAT)), 2) AS avg_stress_level
FROM social_media
GROUP BY job_type
ORDER BY avg_stress_level DESC;

/*Question 4 :How does job satisfaction differ across burnout-frequency groups?*/
SELECT 
    Burnout_Group,
    COUNT(*) AS total_users,
    ROUND(AVG(CAST(job_satisfaction_score AS FLOAT)), 2) AS avg_job_satisfaction
FROM social_media
GROUP BY Burnout_Group
ORDER BY avg_job_satisfaction DESC;

/*Question 5 :How does productivity differ between genders across burnout-frequency groups?*/
SELECT 
    gender,
    Burnout_Group,
    COUNT(*) AS total_users,
    ROUND(AVG(CAST(actual_productivity_score AS FLOAT)), 2) AS avg_productivity_score
FROM social_media
GROUP BY gender, Burnout_Group
ORDER BY gender, Burnout_Group;

/*Question 6 :Which age group and job type combinations show the highest wellbeing risk based on burnout days?*/
SELECT 
    Age_Group,
    job_type,
    COUNT(*) AS total_users,
    ROUND(AVG(CAST(days_feeling_burnout_per_month AS FLOAT)), 2) AS avg_burnout_days
FROM social_media
GROUP BY Age_Group, job_type
ORDER BY avg_burnout_days DESC;


/* Dashboard 04 | Digital Habits & Focus KPI Requirements */

/*KPI 1 :Percentage of users with digital wellbeing enabled*/
SELECT 
    ROUND(
        (COUNT(CASE WHEN has_digital_wellbeing_enabled = 1 OR has_digital_wellbeing_enabled = 'True' THEN 1 END) * 100.0) / COUNT(*), 
        2
    ) AS digital_wellbeing_adoption_rate_pct
FROM social_media;

/*KPI 2 :Percentage of users who use focus apps*/
SELECT 
    ROUND(
        (COUNT(CASE WHEN uses_focus_apps = 1 OR uses_focus_apps = 'True' THEN 1 END) * 100.0) / COUNT(*), 
        2
    ) AS focus_app_adoption_rate_pct
FROM social_media;

/*KPI 3 :Average Pre-Sleep Screen Time */
SELECT 
    ROUND(AVG(CAST(screen_time_before_sleep AS FLOAT)), 2) AS avg_pre_sleep_screen_time
FROM social_media;

/*KPI 4 :Average Work Breaks*/
SELECT 
    ROUND(AVG(CAST(breaks_during_work AS FLOAT)), 2) AS avg_work_breaks
FROM social_media;

/*Question 1 :How does focus-app adoption vary across job types?*/
SELECT 
    job_type,
    COUNT(*) AS total_users,
    COUNT(CASE WHEN uses_focus_apps = 1 OR uses_focus_apps = 'True' THEN 1 END) AS focus_app_users,
    ROUND(
        (COUNT(CASE WHEN uses_focus_apps = 1 OR uses_focus_apps = 'True' THEN 1 END) * 100.0) / COUNT(*), 
        2
    ) AS adoption_rate_pct
FROM social_media
GROUP BY job_type
ORDER BY adoption_rate_pct DESC;

/*Question 2 :How does digital wellbeing adoption differ across age groups?*/
SELECT 
    Age_Group,
    COUNT(*) AS total_users,
    COUNT(CASE WHEN has_digital_wellbeing_enabled = 1 OR has_digital_wellbeing_enabled = 'True' THEN 1 END) AS wellbeing_users,
    ROUND(
        (COUNT(CASE WHEN has_digital_wellbeing_enabled = 1 OR has_digital_wellbeing_enabled = 'True' THEN 1 END) * 100.0) / COUNT(*), 
        2
    ) AS adoption_rate_pct
FROM social_media
GROUP BY Age_Group
ORDER BY Age_Group;

/*Question 3 :How does screen time before sleep differ across age groups?*/
SELECT 
    Age_Group,
    COUNT(*) AS total_users,
    ROUND(AVG(CAST(screen_time_before_sleep AS FLOAT)), 2) AS avg_pre_sleep_screen_time
FROM social_media
GROUP BY Age_Group
ORDER BY Age_Group;

/*Question 4 :How do work breaks differ across job types?*/
SELECT 
    job_type,
    COUNT(*) AS total_users,
    ROUND(AVG(CAST(breaks_during_work AS FLOAT)), 2) AS avg_work_breaks
FROM social_media
GROUP BY job_type
ORDER BY avg_work_breaks DESC;

/*Question 5 :How does focus-app adoption change across productivity scores?*/
SELECT 
    actual_productivity_score,
    COUNT(*) AS total_users,
    COUNT(CASE WHEN uses_focus_apps = 1 OR uses_focus_apps = 'True' THEN 1 END) AS focus_app_users,
    ROUND(
        (COUNT(CASE WHEN uses_focus_apps = 1 OR uses_focus_apps = 'True' THEN 1 END) * 100.0) / COUNT(*), 
        2
    ) AS adoption_rate_pct
FROM social_media
GROUP BY actual_productivity_score
ORDER BY actual_productivity_score;

/*Question 6 :How does digital wellbeing adoption vary across job types?*/
SELECT 
    job_type,
    COUNT(*) AS total_users,
    COUNT(CASE WHEN has_digital_wellbeing_enabled = 1 OR has_digital_wellbeing_enabled = 'True' THEN 1 END) AS wellbeing_users,
    ROUND(
        (COUNT(CASE WHEN has_digital_wellbeing_enabled = 1 OR has_digital_wellbeing_enabled = 'True' THEN 1 END) * 100.0) / COUNT(*), 
        2
    ) AS adoption_rate_pct
FROM social_media
GROUP BY job_type
ORDER BY adoption_rate_pct DESC;


/* Dashboard 05 | Workforce Segmentation & Insights KPI Requirements */

/*KPI 1 :Average Age (Mean age of the workforce)*/
SELECT 
    ROUND(AVG(CAST(age AS FLOAT)), 2) AS avg_age
FROM social_media;

/*KPI 2 :Average Job Satisfaction (Mean job satisfaction score)*/
SELECT 
    ROUND(AVG(CAST(job_satisfaction_score AS FLOAT)), 2) AS avg_job_satisfaction
FROM social_media;

/*KPI 3 :Average Weekly Offline Hours */
SELECT 
    ROUND(AVG(CAST(weekly_offline_hours AS FLOAT)), 2) AS avg_weekly_offline_hours
FROM social_media;

/*KPI 4 :Largest Job Type Segment */
SELECT TOP 1 
    job_type AS largest_job_type_segment,
    COUNT(*) AS user_count
FROM social_media
GROUP BY job_type
ORDER BY user_count DESC;

/*Question 1 :How is the workforce distributed across job types and genders?*/
SELECT 
    job_type,
    gender,
    COUNT(*) AS total_users,
    ROUND((COUNT(*) * 100.0) / SUM(COUNT(*)) OVER(PARTITION BY job_type), 2) AS pct_within_job_type
FROM social_media
GROUP BY job_type, gender
ORDER BY job_type, total_users DESC;

/*Question 2 :How does average age vary across age groups?*/
SELECT 
    Age_Group,
    COUNT(*) AS total_users,
    ROUND(AVG(CAST(age AS FLOAT)), 2) AS avg_age
FROM social_media
GROUP BY Age_Group
ORDER BY Age_Group;

/*Question 3 :How do job types differ in job satisfaction and stress level?*/
SELECT 
    job_type,
    COUNT(*) AS total_users,
    ROUND(AVG(CAST(stress_level AS FLOAT)), 2) AS avg_stress_level,
    ROUND(AVG(CAST(job_satisfaction_score AS FLOAT)), 2) AS avg_job_satisfaction
FROM social_media
GROUP BY job_type
ORDER BY avg_job_satisfaction DESC;

/*Question 4 :How large is each job type and age-group segment, and how productive is it?*/
SELECT 
    job_type,
    Age_Group,
    COUNT(*) AS total_users,
    ROUND(AVG(CAST(actual_productivity_score AS FLOAT)), 2) AS avg_productivity_score
FROM social_media
GROUP BY job_type, Age_Group
ORDER BY job_type, Age_Group;

/*Question 5 :How does the productivity people perceive compare with their actual productivity across job types?*/
SELECT 
    job_type,
    ROUND(AVG(CAST(perceived_productivity_score AS FLOAT)), 2) AS avg_perceived_productivity,
    ROUND(AVG(CAST(actual_productivity_score AS FLOAT)), 2) AS avg_actual_productivity
FROM social_media
GROUP BY job_type
ORDER BY job_type;

/*Question 6 :How do men, women and other genders differ in stress level, sleep and job satisfaction?*/
SELECT 
    gender,
    COUNT(*) AS total_users,
    ROUND(AVG(CAST(stress_level AS FLOAT)), 2) AS avg_stress_level,
    ROUND(AVG(CAST(sleep_hours AS FLOAT)), 2) AS avg_sleep_hours,
    ROUND(AVG(CAST(job_satisfaction_score AS FLOAT)), 2) AS avg_job_satisfaction
FROM social_media
GROUP BY gender
ORDER BY gender;