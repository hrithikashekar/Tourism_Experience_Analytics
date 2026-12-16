-- Tourism Experience Analytics : business SQL queries (SQLite dialect)
-- Tables: transactions_master, users, attractions, attraction_types, visit_modes

-- Q1. Most popular attractions with satisfaction (min 100 visits)
SELECT Attraction, AttractionType, Destination,
       COUNT(*) AS visits, ROUND(AVG(Rating),2) AS avg_rating
FROM transactions_master
GROUP BY Attraction, AttractionType, Destination
HAVING COUNT(*) >= 100
ORDER BY visits DESC;

-- Q2. Under-performing hotspots: busy attractions with below-average rating
WITH overall AS (SELECT AVG(Rating) AS g FROM transactions_master)
SELECT Attraction, COUNT(*) AS visits, ROUND(AVG(Rating),2) AS avg_rating,
       ROUND(SUM(CASE WHEN Rating<=2 THEN 1.0 ELSE 0 END)/COUNT(*)*100,1) AS pct_poor_ratings
FROM transactions_master, overall
GROUP BY Attraction
HAVING COUNT(*) >= 500 AND AVG(Rating) < (SELECT g FROM overall)
ORDER BY avg_rating;

-- Q3. Source markets: top user countries and their average rating
SELECT Country, COUNT(DISTINCT UserId) AS users, COUNT(*) AS visits, ROUND(AVG(Rating),2) AS avg_rating
FROM transactions_master
GROUP BY Country
ORDER BY visits DESC
LIMIT 15;

-- Q4. Visit-mode mix per continent (row percentages)
SELECT Continent, VisitModeName,
       COUNT(*) AS visits,
       ROUND(100.0*COUNT(*)/SUM(COUNT(*)) OVER (PARTITION BY Continent),1) AS pct_of_continent
FROM transactions_master
GROUP BY Continent, VisitModeName
ORDER BY Continent, visits DESC;

-- Q5. Monthly seasonality per destination
SELECT Destination, VisitMonth, COUNT(*) AS visits, ROUND(AVG(Rating),2) AS avg_rating
FROM transactions_master
GROUP BY Destination, VisitMonth
ORDER BY Destination, VisitMonth;

-- Q6. Year-over-year visits and growth
WITH y AS (SELECT VisitYear, COUNT(*) AS visits FROM transactions_master GROUP BY VisitYear)
SELECT VisitYear, visits,
       ROUND(100.0*(visits - LAG(visits) OVER (ORDER BY VisitYear)) / LAG(visits) OVER (ORDER BY VisitYear),1) AS yoy_growth_pct
FROM y ORDER BY VisitYear;

-- Q7. Best attraction type for each visit mode (rank by avg rating, min 100 visits)
SELECT VisitModeName, AttractionType, visits, avg_rating FROM (
  SELECT VisitModeName, AttractionType, COUNT(*) AS visits, ROUND(AVG(Rating),2) AS avg_rating,
         ROW_NUMBER() OVER (PARTITION BY VisitModeName ORDER BY AVG(Rating) DESC) AS rk
  FROM transactions_master GROUP BY VisitModeName, AttractionType HAVING COUNT(*) >= 100)
WHERE rk <= 3 ORDER BY VisitModeName, rk;

-- Q8. Loyal / repeat users: users with 3+ visits (size and satisfaction)
WITH u AS (SELECT UserId, COUNT(*) AS n, ROUND(AVG(Rating),2) AS avg_r FROM transactions_master GROUP BY UserId HAVING COUNT(*) >= 3)
SELECT COUNT(*) AS repeat_users, ROUND(AVG(n),1) AS avg_visits, ROUND(AVG(avg_r),2) AS avg_rating FROM u;

-- Q9. Rating-risk list: attraction x visit-mode cells with low satisfaction (min 50 visits)
SELECT Attraction, VisitModeName, COUNT(*) AS visits, ROUND(AVG(Rating),2) AS avg_rating
FROM transactions_master GROUP BY Attraction, VisitModeName
HAVING COUNT(*) >= 50 AND AVG(Rating) < 3.8
ORDER BY avg_rating;
