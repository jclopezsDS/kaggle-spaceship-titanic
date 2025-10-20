# Spaceship Titanic - Kaggle Competition

**Top 0.4% Solution** achieving 82.02% accuracy through advanced ensemble methods and systematic feature engineering.

![Kaggle Ranking](assets/kaggle_leaderboard.png)
*Current leaderboard position: #6 out of 1,570 submissions (0.82020 score)*

## 🎯 Competition Results

- **Score**: 82.02% accuracy
- **Ranking**: #6 / 1,570 (Top 0.4%)
- **Competition**: [Kaggle Spaceship Titanic](https://www.kaggle.com/competitions/spaceship-titanic)
- **Approach**: Weighted ensemble with optimized feature engineering

## 🛠️ Technical Approach

### Data Processing
- **MICE Imputation**: Multivariate imputation for missing values
- **Feature Engineering**: Created interaction features from age, cabin, and spending patterns
- **Feature Selection**: Reduced from 150 to 52 features via permutation importance

### Modeling Strategy
1. **Individual Models**: Trained XGBoost, LightGBM, and CatBoost
2. **Ensemble Optimization**: Weighted voting with optimized weights
3. **Cross-Validation**: Nested CV for robust performance estimation
4. **Explainability**: SHAP analysis for feature interpretation

## 📊 Performance Metrics

| Metric | Value |
|--------|-------|
| **Public Score** | 82.02% |
| **CV Accuracy** | 81.38% ± 0.58% |
| **High-Confidence Predictions** | 73% (>0.8 probability) |

### Ensemble Composition
- **CatBoost**: 47.66% weight
- **LightGBM**: 29.01% weight  
- **XGBoost**: 23.33% weight

### Key Insights
- **Dominant Feature**: Expenditure (permutation importance: 0.1788)
- **Impact**: Interaction features significantly improved predictions
- **Feature Optimization**: 66% reduction in features with maintained performance

## 📁 Dataset

**Source**: [Kaggle Spaceship Titanic Competition](https://www.kaggle.com/competitions/spaceship-titanic)

**Features**: 13 features including:
- Demographics (age, home planet)
- Cabin information
- Destination
- Expenditure categories (RoomService, FoodCourt, ShoppingMall, Spa, VRDeck)

**Target**: Binary classification (Transported: True/False)

## 💻 Tech Stack

- **ML Libraries**: XGBoost, LightGBM, CatBoost, Scikit-learn
- **Data Processing**: Pandas, NumPy
- **Imputation**: MICE (Multiple Imputation by Chained Equations)
- **Explainability**: SHAP
- **Validation**: Nested Cross-Validation

## 📁 Project Structure

```
spaceship-titanic/
├── notebooks/
│   ├── 01-07_*.ipynb      # Main analysis pipeline
│   └── exploration/        # Experimental notebooks
├── src/                    # Utility functions
├── data/                   # Dataset files
├── models/                 # Trained models (gitignored)
├── submissions/            # Winning submission
└── assets/                 # Documentation images
```

## 🚀 Quick Start

```bash
# Install dependencies
pip install -r requirements.txt

# Run main analysis notebook
jupyter notebook notebooks/05_titanic_spaceship_prediction.ipynb
```

**Note**: Download dataset from [Kaggle competition page](https://www.kaggle.com/competitions/spaceship-titanic/data) and place in `data/` directory.

## 🎓 Key Learnings

### Strengths
- ✅ Effective feature selection reduced dimensionality by 66%
- ✅ MICE imputation handled missing values robustly
- ✅ Ensemble approach balanced model diversity
- ✅ 73% of predictions had high confidence (>0.8)

### Areas for Exploration
- Feature regularization to reduce expenditure dominance
- Advanced ensemble techniques (stacking, blending)
- SHAP-based counterfactual analysis
- Higher-order interaction features

## 📄 License

MIT License

## 👤 Author

**Julian Lopez**  
GitHub: [@jclopezsDS](https://github.com/jclopezsDS)