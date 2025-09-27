# Imports
import pandas as pd
import matplotlib.pyplot as plt

# Load the happiness data from CSV file
# pd.read_csv() is the standard pandas function for reading CSV files

dataframe = pd.read_csv("2019.csv")

# Display basic information about the dataset
# .shape gives us (rows, columns) - very important to know dataset size
print(f"Shape: {dataframe.shape}")
print(f'Info: {dataframe.info()}')
print(f'Description: {dataframe.describe()}')


# show the first 5 rows by default - great for initial inspection
print(dataframe.head)



# Clean the 'Country or region' column by removing leading/trailing whitespace
# .str.strip() removes whitespace from string columns - common data quality issue
dataframe["Country or region"] = dataframe["Country or region"].str.strip()


# Remove any rows with missing values (NaN)
dataframe = dataframe.dropna()


# FILTERING METHOD 1: Using .head() to get top N rows
# This is the simplest filtering - just taking the first N rows
top_20 = dataframe.head(20)
print(f"Happiest Countries:{top_20}")

# Select only specific columns for cleaner output using list of column names
# .to_string(index=False) removes the row index for cleaner display
print(top_20[["Overall rank","Country or region","Score","GDP per capita"]].to_string(index=False))
# FILTERING METHOD 2: Using boolean indexing with conditions
# df[condition] creates a boolean mask and filters rows where condition is True
avg_gdp = dataframe["GDP per capita"].mean()
high_gdp = dataframe[dataframe["GDP per capita"] > avg_gdp]
print(f'Number of High GDP Countries: {len(high_gdp)}')





low_corruption = dataframe[dataframe["Perceptions of corruption"]<0.1]

print(low_corruption[["Overall rank","Country or region","Score","GDP per capita"]].head(10).to_string(index=False))

# FILTERING METHOD 3: Another boolean condition example
# We can combine multiple conditions using & (and), | (or), ~ (not)




# STEP 1: Create a grouping variable
# We'll use the first word of country names as a simple proxy for region
# .str.split() splits strings by spaces, [0] gets the first word
dataframe["Region"] = dataframe["Country or region"].str.strip()[0]


# STEP 2: Group by region and calculate multiple statistics
# .groupby() groups rows by the values in the specified column
# .agg() allows us to calculate multiple statistics at once using a dictionary
country_stats = dataframe.groupby("Region").agg({
    "Score" : ["mean","count","std"],
    "GDP per capita" : "mean",
    "Social support" : "mean",
    "Healthy life expectancy" : "mean"
}).round(3)
        # Mean, count, and standard deviation of happiness scores
        # Mean GDP per capita
        # Mean social support
        # Mean healthy life expectancy
    # Round to 3 decimal places for cleaner output
print(f'Country Stats: {country_stats}')
print()



# Question: How do we measure relationships between different variables?


# STEP 1: Select the variables we want to analyze for correlation
# Correlation measures linear relationships between variables (-1 to +1)
correlation_features = ["Country or region","GDP per capita","Score","Social support","Healthy life expectancy","Freedom to make life choices","Generosity","Perceptions of corruption"]


# STEP 2: Calculate correlation matrix
# .corr() calculates Pearson correlation coefficients between all pairs of variables

matrix = dataframe[correlation_features].corr()
happiness_correlations = matrix["Score"].sort_values(ascending=False)
print(f'Correlation: {happiness_correlations}')




# STEP 3: Focus on correlations with happiness score
# Extract the 'Score' column and sort by correlation strength


# =============================================================================
# TASK 6: DATA VISUALIZATION WITH MATPLOTLIB
# =============================================================================

fig, axes = plt.subplots(2, 3, figsize=(18, 12))
fig.suptitle('World Happiness Report 2019 - Data Analysis', fontsize=16, fontweight='bold')

# PLOT 1: Horizontal Bar Chart - Top 15 Happiest Countries
# Question: How do we create a bar chart to compare values across categories?

top_15 = dataframe.head(15)  # Get top 15 countries
axes[0, 0].barh(range(len(top_15)), top_15['Score'], color='skyblue')
axes[0, 0].set_yticks(range(len(top_15)))  # Set y-axis positions
axes[0, 0].set_yticklabels(top_15['Country or region'], fontsize=8)  # Set country names
axes[0, 0].set_xlabel('Happiness Score')
axes[0, 0].set_title('Top 15 Happiest Countries')
axes[0, 0].invert_yaxis()  # Invert so highest score is at top


# PLOT 2: Scatter Plot - GDP vs Happiness Score
# .scatter() creates scatter plots - perfect for showing relationships
axes[0, 1].scatter(dataframe['GDP per capita'], dataframe['Score'], alpha=0.6, color='green')
axes[0, 1].set_xlabel('GDP per capita')
axes[0, 1].set_ylabel('Happiness Score')
axes[0, 1].set_title('GDP per capita vs Happiness Score')


# PLOT 3: Scatter Plot - Social Support vs Happiness Score
axes[0, 2].scatter(dataframe['Social support'], dataframe['Score'], alpha=0.6, color='orange')
axes[0, 2].set_xlabel('Social Support')
axes[0, 2].set_ylabel('Happiness Score')
axes[0, 2].set_title('Social Support vs Happiness Score')


# PLOT 4: Correlation Heatmap
# Question: How do we visualize relationships between multiple variables at once?
print("Creating Plot 4: Correlation Matrix (Heatmap)")

# .imshow() creates a heatmap - perfect for correlation matrices
# cmap='coolwarm' uses blue for negative, red for positive correlations
# vmin=-1, vmax=1 sets the color scale from -1 to +1
im = axes[1, 0].imshow(matrix, cmap='coolwarm', aspect='auto', vmin=-1, vmax=1)
axes[1, 0].set_xticks(range(len(correlation_features)))  # Set x-axis tick positions
axes[1, 0].set_yticks(range(len(correlation_features)))  # Set y-axis tick positions
# Replace spaces with newlines for better label readability
axes[1, 0].set_xticklabels([col.replace(' ', '\n') for col in correlation_features], rotation=45, ha='right')
axes[1, 0].set_yticklabels([col.replace(' ', '\n') for col in correlation_features])
axes[1, 0].set_title('Correlation Matrix')
# Add colorbar to show what the colors mean
plt.colorbar(im, ax=axes[1, 0], shrink=0.8)

# PLOT 5: Histogram - Distribution of Happiness Scores
# Question: How do we understand the distribution of a single variable?
print("Creating Plot 5: Distribution of Happiness Scores (Histogram)")

# .hist() creates histograms - shows how values are distributed
axes[1, 1].hist(dataframe['Score'], bins=20, color='purple', alpha=0.7, edgecolor='black')
axes[1, 1].set_xlabel('Happiness Score')
axes[1, 1].set_ylabel('Number of Countries')
axes[1, 1].set_title('Distribution of Happiness Scores')
# Add a vertical line showing the mean value
axes[1, 1].axvline(dataframe['Score'].mean(), color='red', linestyle='--', label=f'Mean: {dataframe["Score"].mean():.2f}')
axes[1, 1].legend()  # Show the legend for the mean line

# PLOT 6: Horizontal Bar Chart - Correlation Strengths
# Question: How do we rank and compare correlation strengths?
print("Creating Plot 6: Factors Correlating with Happiness (Bar Chart)")

# Remove self-correlation (Score vs Score = 1.0) for cleaner visualization
happiness_correlations_plot = happiness_correlations.drop('Score')
# Create color list: red for negative correlations, green for positive
colors = ['red' if x < 0 else 'green' for x in happiness_correlations_plot.values]
axes[1, 2].barh(range(len(happiness_correlations_plot)), happiness_correlations_plot.values, color=colors, alpha=0.7)
axes[1, 2].set_yticks(range(len(happiness_correlations_plot)))
axes[1, 2].set_yticklabels([col.replace(' ', '\n') for col in happiness_correlations_plot.index])
axes[1, 2].set_xlabel('Correlation with Happiness Score')
axes[1, 2].set_title('Factors Correlating with Happiness')
# Add vertical line at 0 to separate positive and negative correlations
axes[1, 2].axvline(0, color='black', linestyle='-', alpha=0.3)

# Display all plots
plt.tight_layout()  # Adjust spacing between subplots
plt.show()  # Show the plots