import pandas as pd
import numpy as np

np.random.seed(42)

zones = ['North', 'South', 'East', 'West', 'Central']
products = ['Pizza', 'Burger', 'Pasta', 'Salad', 'Sandwich', 'Sushi', 'Tacos', 'Chicken']
time_of_day = ['Morning', 'Afternoon', 'Evening', 'Night']
weather = ['Sunny', 'Rainy', 'Cloudy', 'Windy']
day_type = ['Weekday', 'Weekend']

zone_preferences = {
    'North': {'Pizza': 0.3, 'Burger': 0.25, 'Pasta': 0.15, 'Salad': 0.1, 'Sandwich': 0.05, 'Sushi': 0.05, 'Tacos': 0.05, 'Chicken': 0.05},
    'South': {'Tacos': 0.3, 'Chicken': 0.25, 'Burger': 0.15, 'Pizza': 0.1, 'Sandwich': 0.08, 'Pasta': 0.07, 'Salad': 0.03, 'Sushi': 0.02},
    'East': {'Sushi': 0.35, 'Salad': 0.2, 'Pasta': 0.15, 'Pizza': 0.1, 'Sandwich': 0.08, 'Burger': 0.07, 'Chicken': 0.03, 'Tacos': 0.02},
    'West': {'Burger': 0.3, 'Pizza': 0.25, 'Sandwich': 0.15, 'Chicken': 0.1, 'Pasta': 0.08, 'Tacos': 0.07, 'Salad': 0.03, 'Sushi': 0.02},
    'Central': {'Pasta': 0.25, 'Pizza': 0.2, 'Burger': 0.15, 'Salad': 0.12, 'Sandwich': 0.1, 'Sushi': 0.08, 'Chicken': 0.06, 'Tacos': 0.04}
}

def generate_order(zone, time, weather_cond, day):
    prefs = zone_preferences[zone].copy()
    
    if time == 'Morning':
        prefs['Sandwich'] *= 1.5
        prefs['Salad'] *= 1.3
    elif time == 'Evening':
        prefs['Pizza'] *= 1.3
        prefs['Pasta'] *= 1.2
    elif time == 'Night':
        prefs['Burger'] *= 1.4
        prefs['Tacos'] *= 1.2
    
    if weather_cond == 'Rainy':
        prefs['Pizza'] *= 1.2
        prefs['Burger'] *= 1.2
    elif weather_cond == 'Sunny':
        prefs['Salad'] *= 1.3
        prefs['Sushi'] *= 1.1
    
    if day == 'Weekend':
        prefs['Pizza'] *= 1.2
        prefs['Burger'] *= 1.3
    
    total = sum(prefs.values())
    prefs = {k: v/total for k, v in prefs.items()}
    
    return np.random.choice(list(prefs.keys()), p=list(prefs.values()))

data = []
for _ in range(5000):
    zone = np.random.choice(zones)
    time = np.random.choice(time_of_day)
    weather_cond = np.random.choice(weather)
    day = np.random.choice(day_type)
    customer_age = np.random.randint(18, 65)
    order_count = np.random.randint(1, 10)
    
    order = generate_order(zone, time, weather_cond, day)
    
    data.append({
        'zone': zone,
        'time_of_day': time,
        'weather': weather_cond,
        'day_type': day,
        'customer_age': customer_age,
        'previous_orders': order_count,
        'ordered_item': order
    })

df = pd.DataFrame(data)
df.to_csv('training_data.csv', index=False)
print(f"Generated {len(df)} records")