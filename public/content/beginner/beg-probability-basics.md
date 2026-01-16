---
title: "Probability Basics"
description: "Fundamental probability concepts essential for understanding uncertainty in ML models and algorithms."
readingTime: "4 hours"
prerequisites: "None"
---

# Probability Basics

## Introduction

Probability is the mathematical language of uncertainty. In machine learning and artificial intelligence, we constantly deal with uncertainty—uncertain data, uncertain predictions, and uncertain model parameters. Understanding probability is fundamental to:

- Building probabilistic models that capture uncertainty
- Understanding ML algorithms like Naive Bayes
- Computing likelihoods and probabilities
- Making decisions under uncertainty
- Understanding model confidence and reliability

This topic covers the foundational probability concepts that form the basis for more advanced ML techniques.

## Basic Probability Concepts

### Sample Space and Events

**Sample Space ($S$)**: The set of all possible outcomes of an experiment.

**Event ($E$)**: A subset of the sample space (a collection of outcomes).

**Example**: Rolling a six-sided die
- Sample space: $S = \{1, 2, 3, 4, 5, 6\}$
- Event "rolling an even number": $E = \{2, 4, 6\}$
- Event "rolling a number greater than 4": $E = \{5, 6\}$

### Probability Axioms

For any events $A$ and $B$:

1. **Non-negativity**: $P(A) \geq 0$
2. **Normalization**: $P(S) = 1$ (probability of sample space is 1)
3. **Additivity**: For mutually exclusive events $A$ and $B$:
   $$P(A \cup B) = P(A) + P(B)$$

### Basic Probability Formula

For equally likely outcomes:

$$P(E) = \frac{\text{Number of favorable outcomes}}{\text{Total number of outcomes}}$$

**Example**: Probability of rolling a 3

$$P(\text{rolling 3}) = \frac{1}{6}$$

**Example**: Probability of drawing an Ace from a standard deck

$$P(\text{Ace}) = \frac{4}{52} = \frac{1}{13}$$

### Complement Rule

The complement of event $A$, denoted $A^c$ or $\bar{A}$, is all outcomes not in $A$.

$$P(A^c) = 1 - P(A)$$

**Example**: Probability of NOT rolling a 6

$$P(\text{not 6}) = 1 - P(6) = 1 - \frac{1}{6} = \frac{5}{6}$$

## Conditional Probability

### Definition

**Conditional probability** is the probability of an event occurring given that another event has already occurred.

$$P(A|B) = \frac{P(A \cap B)}{P(B)}$$

Where:
- $P(A|B)$ is "probability of A given B"
- $P(A \cap B)$ is the probability of both A and B occurring
- $P(B)$ is the probability of B occurring (must be > 0)

### Intuition

Conditional probability updates our belief about event $A$ after we know that event $B$ has occurred.

**Example**: Drawing cards without replacement

A standard deck has 52 cards (4 Aces, 13 Hearts).

What is $P(\text{Ace}|\text{Heart})$?

$$P(\text{Ace}|\text{Heart}) = \frac{P(\text{Ace} \cap \text{Heart})}{P(\text{Heart})}$$
$$= \frac{1/52}{13/52} = \frac{1}{13}$$

This makes sense: if we know the card is a Heart, there's 1 Ace out of 13 Hearts.

### Multiplication Rule

From the definition of conditional probability:

$$P(A \cap B) = P(A|B) \cdot P(B) = P(B|A) \cdot P(A)$$

**Example**: Drawing two Aces without replacement

$$P(\text{Ace}_1 \cap \text{Ace}_2) = P(\text{Ace}_2|\text{Ace}_1) \cdot P(\text{Ace}_1)$$
$$= \frac{3}{51} \cdot \frac{4}{52} = \frac{1}{17} \cdot \frac{1}{13} = \frac{1}{221}$$

### ML Example: Spam Detection

Let:
- $S$ = email is spam
- $W$ = email contains word "free"

If $P(S) = 0.3$ and $P(W|S) = 0.8$ and $P(W|S^c) = 0.1$:

Probability an email is spam given it contains "free":

$$P(S|W) = \frac{P(W|S) \cdot P(S)}{P(W)}$$

First, find $P(W)$ using the law of total probability (covered later).

## Bayes' Theorem

### The Theorem

Bayes' Theorem relates conditional probabilities:

$$P(A|B) = \frac{P(B|A) \cdot P(A)}{P(B)}$$

Or equivalently:

$$P(A|B) = \frac{P(B|A) \cdot P(A)}{P(B|A) \cdot P(A) + P(B|A^c) \cdot P(A^c)}$$

### Components

- **$P(A)$**: Prior probability (belief before seeing evidence)
- **$P(B|A)$**: Likelihood (probability of evidence given hypothesis)
- **$P(A|B)$**: Posterior probability (updated belief after seeing evidence)
- **$P(B)$**: Marginal probability (total probability of evidence)

### Medical Diagnosis Example

A disease affects 1% of the population ($P(D) = 0.01$).

A test is:
- 99% accurate if you have the disease: $P(+|D) = 0.99$
- 95% accurate if you don't have the disease: $P(+|D^c) = 0.05$

What is $P(D|+)$? (Probability you have the disease given a positive test)

$$P(D|+) = \frac{P(+|D) \cdot P(D)}{P(+|D) \cdot P(D) + P(+|D^c) \cdot P(D^c)}$$
$$= \frac{0.99 \cdot 0.01}{0.99 \cdot 0.01 + 0.05 \cdot 0.99}$$
$$= \frac{0.0099}{0.0099 + 0.0495} = \frac{0.0099}{0.0594} \approx 0.167$$

**Interpretation**: Even with a positive test, there's only about 16.7% chance you have the disease! This is because the disease is rare.

### ML Example: Naive Bayes Classifier

Naive Bayes uses Bayes' theorem for classification:

$$P(Y|X) = \frac{P(X|Y) \cdot P(Y)}{P(X)}$$

Where:
- $Y$ is the class label
- $X$ is the feature vector

The "naive" assumption: features are conditionally independent given the class:

$$P(X|Y) = P(x_1, x_2, \ldots, x_n|Y) = \prod_{i=1}^n P(x_i|Y)$$

## Independence and Dependence

### Independent Events

Two events $A$ and $B$ are **independent** if:

$$P(A|B) = P(A)$$

Or equivalently:

$$P(A \cap B) = P(A) \cdot P(B)$$

**Intuition**: Knowing $B$ occurred gives no information about $A$.

**Example**: Rolling two dice
- $A$: First die shows 6
- $B$: Second die shows 6

$$P(A) = \frac{1}{6}, \quad P(B) = \frac{1}{6}$$
$$P(A \cap B) = \frac{1}{36} = \frac{1}{6} \cdot \frac{1}{6} = P(A) \cdot P(B)$$

The events are independent.

### Dependent Events

Events are **dependent** if they are not independent.

**Example**: Drawing cards without replacement
- $A$: First card is an Ace
- $B$: Second card is an Ace

$$P(A) = \frac{4}{52} = \frac{1}{13}$$
$$P(B|A) = \frac{3}{51} = \frac{1}{17} \neq P(B)$$

The events are dependent.

### ML Example: Feature Independence

In Naive Bayes, we assume features are independent given the class. This is often violated in practice, but Naive Bayes still works well in many cases.

**Example**: In spam classification:
- Feature 1: Email contains "free"
- Feature 2: Email contains "money"

These words often appear together, so they're not truly independent. But Naive Bayes assumes independence for computational efficiency.

## Law of Total Probability

### The Law

For mutually exclusive and exhaustive events $B_1, B_2, \ldots, B_n$:

$$P(A) = \sum_{i=1}^n P(A|B_i) \cdot P(B_i)$$

This partitions the sample space and sums over all possibilities.

### Two-Event Case

For events $B$ and $B^c$:

$$P(A) = P(A|B) \cdot P(B) + P(A|B^c) \cdot P(B^c)$$

### Example: False Positive Rate Revisited

Using the medical diagnosis example:

$$P(+) = P(+|D) \cdot P(D) + P(+|D^c) \cdot P(D^c)$$
$$= 0.99 \cdot 0.01 + 0.05 \cdot 0.99$$
$$= 0.0099 + 0.0495 = 0.0594$$

This is the denominator in Bayes' theorem.

### ML Example: Spam Detection (Complete)

Given:
- $P(S) = 0.3$ (30% of emails are spam)
- $P(W|S) = 0.8$ (80% of spam contains "free")
- $P(W|S^c) = 0.1$ (10% of non-spam contains "free")

Find $P(S|W)$:

$$P(W) = P(W|S) \cdot P(S) + P(W|S^c) \cdot P(S^c)$$
$$= 0.8 \cdot 0.3 + 0.1 \cdot 0.7 = 0.24 + 0.07 = 0.31$$

$$P(S|W) = \frac{P(W|S) \cdot P(S)}{P(W)} = \frac{0.8 \cdot 0.3}{0.31} \approx 0.774$$

**Interpretation**: If an email contains "free", there's about 77.4% chance it's spam.

## Discrete Random Variables

### Definition

A **random variable** is a variable whose possible values are numerical outcomes of a random phenomenon.

A **discrete random variable** takes on a countable set of values.

**Example**: Number of heads in 3 coin flips
- Possible values: $\{0, 1, 2, 3\}$

### Probability Mass Function (PMF)

The PMF $P(X = x)$ gives the probability that $X$ takes value $x$.

**Properties**:
1. $P(X = x) \geq 0$ for all $x$
2. $\sum_x P(X = x) = 1$

**Example**: Fair coin tossed twice

Let $X$ = number of heads

$$P(X = 0) = P(TT) = \frac{1}{4}$$
$$P(X = 1) = P(HT) + P(TH) = \frac{2}{4} = \frac{1}{2}$$
$$P(X = 2) = P(HH) = \frac{1}{4}$$

Check: $\frac{1}{4} + \frac{1}{2} + \frac{1}{4} = 1$ ✓

### Cumulative Distribution Function (CDF)

The CDF $F(x) = P(X \leq x)$ gives the probability that $X$ is less than or equal to $x$.

**Example**: For the coin toss example

$$F(0) = P(X \leq 0) = P(X = 0) = \frac{1}{4}$$
$$F(1) = P(X \leq 1) = P(X = 0) + P(X = 1) = \frac{1}{4} + \frac{1}{2} = \frac{3}{4}$$
$$F(2) = P(X \leq 2) = 1$$

## Expected Value and Variance

### Expected Value (Mean)

The expected value $E[X]$ is the weighted average of all possible values:

$$E[X] = \sum_x x \cdot P(X = x)$$

**Interpretation**: Long-run average value if we repeat the experiment many times.

**Example**: Expected value of a die roll

$$E[X] = 1 \cdot \frac{1}{6} + 2 \cdot \frac{1}{6} + 3 \cdot \frac{1}{6} + 4 \cdot \frac{1}{6} + 5 \cdot \frac{1}{6} + 6 \cdot \frac{1}{6}$$
$$= \frac{1 + 2 + 3 + 4 + 5 + 6}{6} = \frac{21}{6} = 3.5$$

### Variance

Variance measures spread around the mean:

$$\text{Var}(X) = E[(X - E[X])^2] = E[X^2] - (E[X])^2$$

**Example**: Variance of a die roll

$$E[X] = 3.5$$
$$E[X^2] = 1^2 \cdot \frac{1}{6} + 2^2 \cdot \frac{1}{6} + \ldots + 6^2 \cdot \frac{1}{6}$$
$$= \frac{1 + 4 + 9 + 16 + 25 + 36}{6} = \frac{91}{6} \approx 15.17$$

$$\text{Var}(X) = 15.17 - (3.5)^2 = 15.17 - 12.25 = 2.92$$

### Standard Deviation

$$\sigma = \sqrt{\text{Var}(X)}$$

**Example**: Standard deviation of a die roll

$$\sigma = \sqrt{2.92} \approx 1.71$$

### ML Example: Expected Loss

In ML, we often minimize expected loss:

$$E[L] = \sum_{y} L(y, \hat{y}) \cdot P(Y = y | X)$$

Where:
- $L(y, \hat{y})$ is the loss function
- $\hat{y}$ is the predicted value
- $Y$ is the true value

## ML/AI Applications

### Naive Bayes Classifier

Naive Bayes uses Bayes' theorem with the naive independence assumption:

$$P(Y|X) \propto P(Y) \cdot \prod_{i=1}^n P(X_i|Y)$$

**Training**: Estimate $P(Y)$ and $P(X_i|Y)$ from training data

**Prediction**: Choose class with highest posterior probability

### Probabilistic Models

Many ML models are inherently probabilistic:
- **Logistic Regression**: Models $P(Y=1|X)$
- **Gaussian Processes**: Provide predictive distributions
- **Bayesian Neural Networks**: Weights are distributions, not fixed values

### Uncertainty Quantification

Probability allows us to quantify uncertainty in predictions:
- **Confidence intervals**: Range of likely values
- **Prediction intervals**: Range for future observations
- **Credible intervals**: Bayesian version of confidence intervals

### Maximum Likelihood Estimation (MLE)

MLE finds parameters that maximize the probability of observed data:

$$\hat{\theta} = \arg\max_{\theta} P(D|\theta)$$

Where $D$ is the observed data and $\theta$ are model parameters.

## Code Examples

### Python: Basic Probability Calculations

```python
import numpy as np

# Basic probability
def probability(favorable, total):
    """Calculate probability of an event"""
    return favorable / total

# Examples
print("Basic Probabilities:")
print(f"P(rolling 3) = {probability(1, 6):.4f}")
print(f"P(rolling even) = {probability(3, 6):.4f}")
print(f"P(drawing Ace) = {probability(4, 52):.4f}")

# Complement rule
def complement(p):
    """Calculate probability of complement"""
    return 1 - p

print(f"\nP(not rolling 6) = {complement(probability(1, 6)):.4f}")

# Multiplication rule (independent events)
def independent_joint(p_a, p_b):
    """Calculate P(A ∩ B) for independent events"""
    return p_a * p_b

print(f"\nP(rolling 6 on both dice) = {independent_joint(probability(1, 6), probability(1, 6)):.6f}")
```

### Python: Conditional Probability

```python
def conditional_probability(p_a_and_b, p_b):
    """Calculate P(A|B)"""
    if p_b == 0:
        return 0
    return p_a_and_b / p_b

# Example: Drawing cards
p_ace = 4/52  # P(Ace)
p_heart = 13/52  # P(Heart)
p_ace_and_heart = 1/52  # P(Ace ∩ Heart)

print("Conditional Probability:")
print(f"P(Ace|Heart) = {conditional_probability(p_ace_and_heart, p_heart):.4f}")

# Medical diagnosis example
p_disease = 0.01  # P(D)
p_positive_given_disease = 0.99  # P(+|D)
p_positive_given_no_disease = 0.05  # P(+|D^c)

# Law of total probability
p_positive = (p_positive_given_disease * p_disease + 
               p_positive_given_no_disease * (1 - p_disease))

# Bayes' theorem
p_disease_given_positive = (p_positive_given_disease * p_disease) / p_positive

print(f"\nMedical Diagnosis:")
print(f"P(D|+) = {p_disease_given_positive:.4f} ({p_disease_given_positive*100:.2f}%)")
```

### Python: Bayes' Theorem

```python
def bayes_theorem(p_a, p_b_given_a, p_b_given_not_a):
    """
    Apply Bayes' theorem
    P(A|B) = P(B|A) * P(A) / P(B)
    """
    p_not_a = 1 - p_a
    p_b = p_b_given_a * p_a + p_b_given_not_a * p_not_a
    return (p_b_given_a * p_a) / p_b

# Spam detection example
p_spam = 0.3  # P(S)
p_word_given_spam = 0.8  # P(W|S)
p_word_given_not_spam = 0.1  # P(W|S^c)

p_spam_given_word = bayes_theorem(p_spam, p_word_given_spam, p_word_given_not_spam)

print("Bayes' Theorem:")
print(f"P(Spam|'free') = {p_spam_given_word:.4f} ({p_spam_given_word*100:.2f}%)")

# Multiple words (simplified)
p_spam_given_free_and_money = bayes_theorem(
    p_spam_given_word,  # Use previous result as new prior
    0.7,  # P('money'|Spam)
    0.05   # P('money'|Not Spam)
)

print(f"P(Spam|'free' and 'money') = {p_spam_given_free_and_money:.4f} ({p_spam_given_free_and_money*100:.2f}%)")
```

### Python: Random Variables and Expected Value

```python
import numpy as np

def expected_value(values, probabilities):
    """Calculate expected value E[X]"""
    return sum(v * p for v, p in zip(values, probabilities))

def variance(values, probabilities):
    """Calculate variance Var(X) = E[X²] - (E[X])²"""
    e_x = expected_value(values, probabilities)
    e_x2 = sum(v**2 * p for v, p in zip(values, probabilities))
    return e_x2 - e_x**2

def standard_deviation(var):
    """Calculate standard deviation"""
    return np.sqrt(var)

# Example: Fair die
values = [1, 2, 3, 4, 5, 6]
probabilities = [1/6] * 6

e_x = expected_value(values, probabilities)
var_x = variance(values, probabilities)
std_x = standard_deviation(var_x)

print("Random Variable: Fair Die")
print(f"E[X] = {e_x:.4f}")
print(f"Var(X) = {var_x:.4f}")
print(f"σ = {std_x:.4f}")

# Example: Biased coin (P(Heads) = 0.7)
values = [0, 1]  # 0 = Tails, 1 = Heads
probabilities = [0.3, 0.7]

e_x = expected_value(values, probabilities)
var_x = variance(values, probabilities)
std_x = standard_deviation(var_x)

print(f"\nRandom Variable: Biased Coin (P(H) = 0.7)")
print(f"E[X] = {e_x:.4f}")
print(f"Var(X) = {var_x:.4f}")
print(f"σ = {std_x:.4f}")
```

### Python: Naive Bayes Classifier (Simplified)

```python
import numpy as np
from collections import defaultdict

class NaiveBayes:
    """Simplified Naive Bayes classifier"""
    
    def __init__(self):
        self.class_priors = {}
        self.feature_likelihoods = {}
        self.classes = []
    
    def fit(self, X, y):
        """Train the classifier"""
        self.classes = np.unique(y)
        n_samples, n_features = X.shape
        
        # Calculate class priors P(Y)
        for c in self.classes:
            self.class_priors[c] = np.sum(y == c) / n_samples
        
        # Calculate feature likelihoods P(X_i|Y)
        for c in self.classes:
            X_c = X[y == c]
            self.feature_likelihoods[c] = {}
            
            for feature_idx in range(n_features):
                # For binary features
                feature_values, counts = np.unique(X_c[:, feature_idx], return_counts=True)
                self.feature_likelihoods[c][feature_idx] = dict(zip(feature_values, counts / len(X_c)))
    
    def predict_proba(self, X):
        """Predict class probabilities"""
        predictions = []
        
        for sample in X:
            class_probs = {}
            
            for c in self.classes:
                # Start with prior P(Y)
                prob = self.class_priors[c]
                
                # Multiply by likelihoods P(X_i|Y)
                for feature_idx, feature_value in enumerate(sample):
                    likelihood = self.feature_likelihoods[c][feature_idx].get(feature_value, 1e-10)
                    prob *= likelihood
                
                class_probs[c] = prob
            
            # Normalize
            total = sum(class_probs.values())
            for c in class_probs:
                class_probs[c] /= total
            
            predictions.append(class_probs)
        
        return predictions
    
    def predict(self, X):
        """Predict class labels"""
        probas = self.predict_proba(X)
        return [max(p.keys(), key=lambda k: p[k]) for p in probas]

# Example usage
# Simple spam detection: [contains_free, contains_money, contains_click]
X_train = np.array([
    [1, 1, 1],  # Spam
    [1, 0, 1],  # Spam
    [0, 1, 0],  # Spam
    [0, 0, 0],  # Not spam
    [0, 0, 1],  # Not spam
    [1, 0, 0],  # Not spam
])
y_train = np.array(['spam', 'spam', 'spam', 'not spam', 'not spam', 'not spam'])

# Train
nb = NaiveBayes()
nb.fit(X_train, y_train)

# Predict
X_test = np.array([
    [1, 1, 0],  # Likely spam
    [0, 0, 0],  # Likely not spam
])

predictions = nb.predict(X_test)
probas = nb.predict_proba(X_test)

print("Naive Bayes Classifier:")
for i, (pred, prob) in enumerate(zip(predictions, probas)):
    print(f"Sample {i+1}: Predicted = {pred}")
    print(f"  Probabilities: {prob}")
```

### Python: Monte Carlo Simulation

```python
import numpy as np

def monte_carlo_probability(n_simulations=100000):
    """Estimate probability using Monte Carlo simulation"""
    
    # Example: Probability of getting at least one 6 in 3 dice rolls
    results = []
    
    for _ in range(n_simulations):
        # Roll 3 dice
        rolls = np.random.randint(1, 7, 3)
        # Check if at least one is 6
        results.append(np.any(rolls == 6))
    
    estimated_prob = np.mean(results)
    exact_prob = 1 - (5/6)**3  # 1 - P(no 6s)
    
    print(f"Monte Carlo Simulation:")
    print(f"Estimated probability: {estimated_prob:.6f}")
    print(f"Exact probability: {exact_prob:.6f}")
    print(f"Error: {abs(estimated_prob - exact_prob):.6f}")
    
    return estimated_prob

# Example: Birthday problem
def birthday_problem(n_people, n_simulations=10000):
    """Estimate probability that at least two people share a birthday"""
    
    matches = 0
    
    for _ in range(n_simulations):
        birthdays = np.random.randint(1, 366, n_people)
        if len(birthdays) != len(set(birthdays)):
            matches += 1
    
    return matches / n_simulations

print("\nBirthday Problem:")
for n in [23, 30, 40, 50]:
    prob = birthday_problem(n)
    print(f"P(match with {n} people) = {prob:.4f}")
```

## Summary

### Key Takeaways

1. **Sample Space and Events**: Sample space is all possible outcomes; events are subsets of the sample space.

2. **Probability Axioms**: Non-negativity, normalization, and additivity form the foundation of probability theory.

3. **Conditional Probability**: $P(A|B) = \frac{P(A \cap B)}{P(B)}$. Updates beliefs based on new information.

4. **Bayes' Theorem**: $P(A|B) = \frac{P(B|A) \cdot P(A)}{P(B)}$. Fundamental for updating probabilities with evidence.

5. **Independence**: Events are independent if $P(A|B) = P(A)$ or $P(A \cap B) = P(A) \cdot P(B)$.

6. **Law of Total Probability**: $P(A) = \sum_i P(A|B_i) \cdot P(B_i)$. Partitions the sample space.

7. **Random Variables**: Variables that take numerical values based on random outcomes.

8. **Expected Value**: $E[X] = \sum_x x \cdot P(X = x)$. Long-run average.

9. **Variance**: $\text{Var}(X) = E[X^2] - (E[X])^2$. Measures spread around the mean.

10. **ML Applications**:
    - Naive Bayes classification uses Bayes' theorem
    - Probabilistic models quantify uncertainty
    - Maximum likelihood estimation finds optimal parameters

### Related Topics

- **Statistics Basics**: Using probability for data analysis and inference
- **Probability Distributions**: Working with specific probability distributions
- **Statistical Inference**: Drawing conclusions from data using probability
- **Bayesian Inference**: Advanced probabilistic reasoning

### Practice Problems

1. A fair coin is tossed 3 times. What is the probability of getting exactly 2 heads?

2. Given $P(A) = 0.6$, $P(B) = 0.4$, and $P(A \cap B) = 0.2$, find $P(A|B)$ and $P(B|A)$.

3. A disease affects 2% of the population. A test is 98% accurate if you have the disease and 95% accurate if you don't. What is $P(\text{disease}|+)$?

4. Calculate the expected value and variance of rolling two fair dice and summing the results.

5. Implement a simple Naive Bayes classifier for a binary classification problem.

### References

- Khan Academy: Probability and Statistics
- "Introduction to Probability" by Bertsekas and Tsitsiklis
- "Probability and Statistics" by Degroot and Schervish
- "Pattern Recognition and Machine Learning" by Christopher Bishop
- "Mathematics for Machine Learning" by Deisenroth, Faisal, and Ong
