# Hacker News Front Page – EDA Summary

## Guiding Questions
- What is the distribution of story ranks, votes, and comment counts?
- How strongly are votes and comments associated with one another?
- Which stories deviate most from the expected rank-vote relationship?
- Are there potential data-quality issues (missing data, duplicated rows, zeros)?
- Does the top-ranked cohort behave differently from the remaining stories?

## Key Insights
- Votes range from 0 to 842 (median: 149.5).
- Comments range from 0 to 832 (median: 89.0).
- Spearman correlation between votes and comments: 0.933
- Highest-voted story: 'alpr.watch' with 842 votes and 394 comments.
- Most-discussed story: 'Mozilla appoints new CEO Anthony Enzor-Demeo' with 832 comments and 561 votes.

## Potential Issues
- 0 duplicated rows detected; 0 missing values.
- 1 stories with zero votes and 2 stories with zero comments.

## Next Steps
- Investigate stories with zero engagement for potential scraping issues or edge cases.
- Compare engagement metrics over time by collecting additional snapshots.
- Enrich the dataset with metadata (e.g., domain categories) to explain outliers.