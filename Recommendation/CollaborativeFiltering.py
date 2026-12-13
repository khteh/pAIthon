import numpy, pandas
from surprise import Dataset, Reader, KNNWithMeans, SVD
from surprise.model_selection import GridSearchCV, KFold
from utils.GPU import InitializeGPU
"""
https://realpython.com/build-recommendation-engine-collaborative-filtering/
Mock up user-based similarity with one new user "E" who has rated only movie 1"

r[i,j] = 1 if user j has rated movie i, 0 otherwise
y[i,j] = rating given by user j for movie i, if r[i,j] = 1
w[j], b[j] = parameters for user j
x[i] = features of movie i
m[j] = # movies rated by user j
n = # features
Nu = # users
Nm = # movies
Cost function for a single user: J(w[j],b[j]) = sum((w[j] * x[i] + b[i] - y[i,j]) ** 2) / 2m[j] + lambda * sum(w[j] ** 2) / 2m[j] for all r[i,j] == 1
Cost function for all users: J(w,b) = sum(sum((w[j] * x[i] + b[i] - y[i,j])) ** 2) / 2m[j] + lambda * sum(sum(w[j] ** 2)) / 2m[j] for all r[i,j] == 1

Suppose we know the w[j], b[j], we can estimate features using these cost functions
Cost function for a single feature: J(x[j]) = sum((w[j] * x[i] + b[i] - y[i,j]) ** 2) / 2m[j] + lambda * sum(x[i] ** 2) / 2m[j] for all r[i,j] == 1
Cost function for all features: J(x) = sum(sum((w[j] * x[i] + b[i] - y[i,j])) ** 2) / 2m[j] + lambda * sum(sum(x[i] ** 2)) / 2m[j] for all r[i,j] == 1
This is only possible in Collaborative filtering because we have relevant data to do this "reverse engineering" from Y to features. Not possible in linear regression.

Putting the 2 above together, we have:
J(w,b,x) = sum((w[j] * x[i] + b[j] - y[i,j]) ** 2) / 2 + lambda * sum(sum(w[j] ** 2)) / 2 + lambda * sum(sum(x[i] ** 2)) / 2 for all r[i,j] == 1. Ignore /m[j] to simplify it.
With this, we could use Gradient Descent optimizer to learn w,b AND x. Now, x, the feature becomes a parameter. This is only possible in Collaborative Filtering because of the nature of input data.

This works also for binary classification by using g(z).

Mean Normalization: Makes training faster and prediction of new row / column more reasonable instead of '0'. Without the mean of the rows/cols, 'w' ~= 0 (because of regularization) and therefore, 'z' is likely to be 0.

To find item k with x[k] similar to x[i]: Min(sum((x[k] - x[i]) ** 2))

Limitations:
(1) Cold start problem. For example,
    (i) Rank new items that few users have rated.
    (ii) Show something reasonable to new users who have rated only a few items.
(2) It doesn't give a natural way to use side information or additional information about items or users. For example,
    (i) Items: Genre, movie stars, studio, authors, etc.
    (ii) Users: Demographics (age, gender, location), expressed preferences, types of devices/browsers used to access the application, etc.

The trade-offs between memory-based and model-based methods:
	                                Memory-based (KNN)	                                                            Model-based (SVD)
Explaining a prediction	            Easy: "because you rated movie 1 a 3"	                                        Hard: latent factors have no names
Cost as data grows	                Grows with all the stored ratings and the similarity matrix (items² or users²)	Fixed-size parameters, fast predictions
Sparse data (few shared ratings)	Suffers: few reliable similarities, hence min_support	                        Usually copes better; often more accurate on large, sparse data

The last row in the table is about how each method copes when most of the ratings table is empty, which is the normal case for recommenders.
How sparse ml-100k is. 943 users × 1,682 movies makes about 1.59 million possible ratings, but only 100,000 exist. That's about 6% of the table filled and 94% empty.

RMSE and MAE are measured in the same units as the ratings themselves:
- MAE 0.74 means a prediction is off by 0.74 rating points on average. For example, it predicts 3.26 when the user actually gave 4.
- RMSE 0.94 is in rating points too. It isn't a plain average, though: it squares the errors, averages them and takes the square root, so big misses weigh more.
- "Beats it by 0.02 stars" means SVD's RMSE is 0.02 rating points lower than KNN's (0.9228 vs 0.9427).
On a different scale, the same numbers would mean something else. On a 1–10 scale, for instance, an error of 0.74 would be relatively half as big. 

How to read the numbers in the results table:
1. RMSE and MAE are prediction errors in rating points on the 1–5 scale. Lower is better. The best KNN setting misses a held-out rating by 0.74 rating points on average (MAE). 
   RMSE (0.94) is higher than MAE because it squares the errors before averaging, so big misses count more.
2. rank is the order by RMSE, 1 being best. The "Score:" line above the table repeats the rank-1 result.
3. Every score is averaged over the same 3 test folds, so all the KNN rows and SVD are scored on the same data.

What the KNN table says:
1. Item-based beats user-based. All six user_based False rows rank above all six True rows. This isn't because movies have more ratings. On ml-100k a movie has about 59 ratings on average and a user about 106. 
   The likelier reason is that a movie's audience is fairly consistent, while one user's ratings mix many tastes, so item–item similarities are more reliable. Item-based KNN usually wins on MovieLens for this reason.
2. msd beats cosine within each group.
3. min_support shows opposite trends, but the effects are small. For item-based, a lower value scored better (3 > 4 > 5), since a higher one throws away useful neighbours. For user-based, it was the reverse (5 best). 
   Those user-based gaps are only about 0.001, though, which may be noise. The std_test_rmse column in gs.cv_results shows the spread from fold to fold. 
   Later runs with min_support 1, 2 and 3 confirmed this: for item-based msd, the scores were almost identical.
   For cosine, 1 was the worst, because one shared rating always gives a cosine similarity of exactly 1.
4. ItemBasedSimilarityPrediction() setting (cosine, item-based, min_support 1) wasn't in this grid. The closest row is min_support 3 at rank 4 (RMSE 0.9495). 
   The later grid included the exact setting, which scored 0.9504.
The whole table spans only 0.014 RMSE (0.9441 to 0.9584). The choices matter, but not much.

Why SVD came out better (0.922), and how it got there:
1. The result. The best SVD setting (n_epochs 50, lr_all 0.01, reg_all 0.1) scores 0.922 RMSE, against 0.943 for the best KNN setting (item-based, msd) on the same folds. 
   That's 0.02 rating points better. Even the worst setting in the final SVD grid (0.944) about matches the best KNN.
2. Why it does better. The ratings table is about 94% empty. KNN can only compare two movies through users who rated both, so many similarities are missing or rest on thin evidence. 
   SVD instead learns a vector for every user and every movie from all the ratings, so information spreads across the whole table. 
   Two movies with no shared raters can still end up with similar vectors. Regularisation (reg_all) keeps the vectors of thinly rated users and movies small, so their predictions lean on averages rather than overreacting.
"""
class CollaborativeFiltering():
    _data = None
    _cv = None
    def __init__(self):
        self._prepare_data()
        # One fixed 3-fold split shared by both grid searches, so their scores come from the same test sets and can be compared directly.
        # With an int random_state, every call to split() shuffles the same way and gives the same folds.
        self._cv = KFold(n_splits=3, random_state=0)

    def _prepare_data(self):
        self._data = Dataset.load_builtin("ml-100k")

    def cofi_cost_func(self, X, W, b, Y, R, lambda_):
        """
        Returns the cost for the content-based filtering
        Args:
        X (ndarray (num_movies,num_features)): matrix of item features
        W (ndarray (num_users,num_features)) : matrix of user parameters
        b (ndarray (1, num_users)            : vector of user parameters
        Y (ndarray (num_movies,num_users)    : matrix of user ratings of movies
        R (ndarray (num_movies,num_users)    : matrix, where R(i, j) = 1 if the i-th movies was rated by the j-th user
        lambda_ (float): regularization parameter
        Returns:
        J (float) : Cost
        """
        nm, nu = Y.shape
        J = 0
        param = 0
        w_sum = numpy.sum(numpy.square(W))
        x_sum = numpy.sum(numpy.square(X))
        # 𝐗: nm x 10; W: nu x 10
        for j in range(nu):
            w = W[j,:]
            b_j = b[0,j]
            for i in range(nm):
                if R[i,j]:
                    x = X[i,:]
                    y = Y[i,j]
                    r = R[i,j]
                    param += ((w @ x) + b_j - y) ** 2
        print(f"param: {param}, w_sum: {w_sum}, x_sum: {x_sum}")
        J = (param + w_sum * lambda_ + x_sum * lambda_) / 2
        print(f"J: {J}")
        return J

    def ItemBasedSimilarityPrediction(self):
        """
        Memory Based (KNNWithMeans).
        The first category includes algorithms that are memory based, in which statistical techniques are applied to the entire dataset to calculate the predictions.
        What this mean is that the predictions are calculated from the whole ratings table each time, not from a model learned from it.

        - Training only computes similarities between items (or users) from the ratings, and keeps the entire ratings table.
        - Each prediction goes back to the stored ratings: it finds the user's ratings of similar items and takes a weighted average.
        - The "statistical techniques" are exactly that: similarity measures (cosine, msd, pearson) and weighted averages, applied to the raw ratings.

        This example shows it in action. E's predicted 4.15 for movie 2 is built entirely from stored ratings:

        - Movie 2's average rating is 3.75 (users A–D: 2, 4, 4, 5).
        - Movie 1's average is 2.6. E gave movie 1 a 3, which is 0.4 above that.
        - Movie 1 is very similar to movie 2 (cosine 0.970) and it's the only neighbour, so E's +0.4 carries over in full: 3.75 + 0.4 = 4.15.

        This method builds a hand-made dataset of 9 ratings: 5 users (A–E) and 2 movies. User E has rated only movie 1, and the function predicts how E would rate movie 2, using item-based similarity (user_based: False, cosine). 
        This is to show how a single prediction comes about, not how accurate the method is.
        """
        print(f"=== {self.ItemBasedSimilarityPrediction.__name__} ===")
        ratings_dict = {
            "item": [1, 2, 1, 2, 1, 2, 1, 2, 1],
            "user": ['A', 'A', 'B', 'B', 'C', 'C', 'D', 'D', 'E'],
            "rating": [1, 2, 2, 4, 2.5, 4, 4.5, 5, 3],
        }
        df = pandas.DataFrame(ratings_dict)
        reader = Reader(rating_scale=(1,5))
        # Load Pandas dataframe
        similar_ratings = Dataset.load_from_df(df[["user", "item", "rating"]], reader)

        # sim_options is a dictionary that configures how KNNWithMeans, and Surprise's other neighbour-based algorithms, measure how alike two items or two users are.
        sim_options = {
            "name": "cosine",
            "user_based": False, # Compute similarities between items
        }
        algo = KNNWithMeans(sim_options=sim_options)
        train = similar_ratings.build_full_trainset()
        algo.fit(train)
        predict = algo.predict('E', 2) # algo.predict(uid, iid) -- predict the rating score of the iid of uid
        print(f"User E is predicted to rate movie 2 as {predict.est}")

    def KNNWithMeansParametersTuning(self):
        """
        With a dict of all parameters, GridSearchCV tries all the combinations of parameters and reports the best parameters for any accuracy measure
        For example, you can check which similarity metric works best for your data in memory-based approaches:
        https://surprise.readthedocs.io/en/stable/model_selection.html

        Load the builtin Movielens-100K data
        min_support protects against similarities based on too little evidence. With items compared (user_based: False), two movies' support is the number of users who rated both. 
        With users compared, it's the number of movies both users rated. If the support is below min_support, Surprise sets that similarity to 0, so the pair is ignored. 
        Two movies rated by only one shared person could look perfectly similar by coincidence, and min_support stops that coincidence from driving a prediction.
        ItemBasedSimilarityPrediction shows it clearly: Movies 1 and 2 have a support of 4, because users A, B, C and D rated both:
        
        min_support	                Similarity of movie 1 and movie 2	E's predicted rating for movie 2
        1 (default) or 4	            0.970	                            4.15, using E's rating of the similar movie 1
        5	                            0 (4 shared ratings < 5)	        3.75, just movie 2's average rating, since it has no neighbours left
        
        So in the grid search, min_support of 1, 2 or 3 trades coverage for reliability. Higher values ignore more weak similarities, but more predictions then fall back to plain averages.
        One thing that's easy to mix up: k and min_k are arguments of KNNWithMeans itself, not of sim_options. They set the maximum and minimum number of neighbours used for each prediction. 
        min_support, by contrast, decides which similarities count in the first place.

        min_support=1:
        It means a similarity counts as soon as the two items share at least one rating, i.e. at least one user rated both movies (or, for user-based, at least one movie rated by both users). 
        In practice it's no filter at all. It's also Surprise's default, and what ItemBasedSimilarityPrediction() uses.

        The one thing it rules out is pairs with no shared ratings. Those have nothing to compare, so their similarity is 0 anyway.

        The risk is that a single shared rating can look like a perfect match:

        cosine: with one shared rating, each movie is a 1-number vector, like [4] and [5]. Two positive numbers always point the same way, so the similarity is exactly 1, the maximum.
        msd: if that one user gave both movies the same rating, the mean squared difference is 0, so the similarity is 1/(0 + 1) = 1, again the maximum.

        So with min_support=1, two movies that happen to share one viewer can be treated as perfect neighbours, even though one person's taste proves little. 
        Higher values (2, 3, …) require more shared ratings before a similarity counts.
        That's why the grid tries 1, 2 and 3: to see whether the extra coverage from accepting thin evidence helps more than the noise it brings in.

        Why memory-based (KNN) suffers. Two movies' similarity is computed only from users who rated both. With 94% of the table empty:
        1. Many pairs share no raters at all, so their similarity is 0 and they can't be neighbours.
        2. Many more share just a handful, so their similarity rests on thin evidence. With one shared rating, cosine is always exactly 1, which you saw in your own table: min_support 1 was the worst cosine setting.
        3. min_support cuts the noise but costs neighbours. Raising it throws out weak similarities, so more predictions run short of neighbours and fall back to plain averages. You're always trading noise against coverage.
        """
        print(f"\n=== {self.KNNWithMeansParametersTuning.__name__} ===")
        sim_options = {
            "name": ["msd", "cosine"],
            "min_support": [1, 2, 3], # The minimum number of shared ratings needed for a similarity to count
            "user_based": [False, True],
        }
        param_grid = {"sim_options": sim_options}
        gs = GridSearchCV(KNNWithMeans, param_grid, measures=["rmse", "mae"], cv=self._cv) # the scores will also repeat exactly from run to run for KNN
        gs.fit(self._data)
        print(f"Score: {gs.best_score["rmse"]}, params: {gs.best_params["rmse"]}")
        # Every combination, best RMSE first. The rows with name cosine and user_based False use the same similarity as ItemBasedSimilarityPrediction,
        # so they are its score on real data, comparable with the best score above and with SVDParametersTuning's.
        results = pandas.DataFrame(gs.cv_results)
        sim = pandas.json_normalize(results["params"].map(lambda p: p["sim_options"]).tolist())
        scores = results[["mean_test_rmse", "mean_test_mae", "rank_test_rmse"]].rename(columns={"mean_test_rmse": "rmse", "mean_test_mae": "mae", "rank_test_rmse": "rank"})
        print(pandas.concat([scores, sim], axis=1).sort_values("rank").to_string(index=False, float_format="%.4f"))

    def SVDParametersTuning(self):
        """
        Model Based
        The second category covers the Model based approaches, which involve a step to reduce or compress the large but sparse user-item matrix.     

        - Training learns a compact summary: a short vector of numbers for each user and each item, like the w and x in the cost function at the top of the module.
        - After training, predictions use only those learned numbers, roughly a user's vector multiplied by an item's vector plus biases. The original ratings aren't consulted at all.

        Similarly, for model-based approaches, we can use Surprise to check which values for the following factors work best:
        - n_epochs is the number of iterations of SGD, which is basically an iterative method used in statistics to minimize a function.
        - lr_all is the learning rate for all parameters, which is a parameter that decides how much the parameters are adjusted in each iteration.
        - reg_all is the regularization term for all parameters, which is a penalty term added to prevent overfitting.

        Why model-based (SVD) usually copes better. SVD never compares two movies directly. Every rating nudges one user's vector and one movie's vector, so information spreads through the whole table:
        1. Movies with no shared raters can still end up similar. If movie A is liked by users who also like movie B, and movie C's fans also like B, then A and C get similar vectors even if no one rated both. KNN would give them a similarity of 0.
        2. Regularisation (reg_all) handles thinly rated users and movies. With only a few ratings, their vectors stay small, so predictions lean on the averages and biases rather than overreacting. That's why reg_all mattered most in your SVD table.

        Rules of thumb for tuning (GirdSearchCV):
        1. If the winner is at an edge, extend the grid past that edge.
        2. If the winner is in the middle, that parameter is settled.
        3. Stop when the gains get as small as the noise. Here, changing only SVD's random seed moved the score by about 0.0007, so smaller gains mean nothing.
        4. Fix the folds (KFold(n_splits=3, random_state=0), shared by both searches - KNN and SVD here) and SVD's seed (random_state 0), so that differences come from the settings, not from a different split or random start.
        4. Print the whole grid, not just the winner. The final table shows reg_all mattered most: all the 0.1 rows score 0.922–0.925, 0.15 scores 0.925–0.932, and 0.2 scores 0.937–0.944.
        """
        print(f"\n=== {self.SVDParametersTuning.__name__} ===")
        param_grid = {
            # The first grid (n_epochs 5/10, lr_all 0.002/0.005, reg_all 0.4/0.6) stopped training early and shrank the factors hard: best RMSE 0.9639, worse than KNN.
            # The second (n_epochs 20/30, lr_all 0.005/0.01, reg_all 0.02/0.05/0.1) gave 0.9228, but its best setting (30, 0.01, 0.1) sat at the top edge of all three ranges,
            # so this grid continues in that direction: more epochs, a higher learning rate and stronger regularisation.
            "n_epochs": [30, 50],
            "lr_all": [0.01, 0.02],
            "reg_all": [0.1, 0.15, 0.2],
            # SVD starts its factors from random values. A fixed seed makes the scores repeat exactly from run to run, like KNN's.
            "random_state": [0]
        }
        gs = GridSearchCV(SVD, param_grid, measures=["rmse", "mae"], cv=self._cv)
        gs.fit(self._data)
        print(f"Score: {gs.best_score["rmse"]}, params: {gs.best_params["rmse"]}")
        # Every combination, best RMSE first (random_state is the same in every row, so it's left out)
        results = pandas.DataFrame(gs.cv_results)
        params = pandas.json_normalize(results["params"].tolist()).drop(columns="random_state")
        scores = results[["mean_test_rmse", "mean_test_mae", "rank_test_rmse"]].rename(columns={"mean_test_rmse": "rmse", "mean_test_mae": "mae", "rank_test_rmse": "rank"})
        print(pandas.concat([scores, params], axis=1).sort_values("rank").to_string(index=False, float_format="%.4f"))

if __name__ == "__main__":
    InitializeGPU()
    collaborativeFiltering = CollaborativeFiltering()
    collaborativeFiltering.ItemBasedSimilarityPrediction()  
    collaborativeFiltering.KNNWithMeansParametersTuning()
    collaborativeFiltering.SVDParametersTuning()