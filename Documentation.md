# Project Description

## Goal

Implement R package (*SDDR*) in Python (*PySDDR*)

## Description

SDDR: A unified network architecture for deep distributional regression, in which entire distributions can be learned in a general framework of interpretable regression models and deep neural networks.
<img width="685" alt="SDDR" src="https://user-images.githubusercontent.com/44869855/154695020-f87459a3-8c07-49f4-a69f-c9e9915ac77d.png">

## Resources

*R Github Repo:* https://github.com/neural-structured-additive-learning/deepregression

*Python Github Repo:* https://github.com/HelmholtzAI-Consultants-Munich/PySDDR

*SDDR Pre-Print*: https://arxiv.org/abs/2002.05777

SDDR application *Pre-Print:* https://arxiv.org/pdf/2104.02705.pdf

# Pipeline

 <img width="984" alt="PySDDR_pipeline" src="https://user-images.githubusercontent.com/44869855/154695308-9b5a3908-9320-48d2-91bc-2932697f0684.png">

## Splines

each of the J splines fj for j in 1,...,J sums to zero over the domain of its feature. You can achieve this by using a more efficient QR decomposition as the one that we have to use for the orthogonalisation of deep neural networks. Should work for any B matrix.

Example:
```
import numpy as np

B = np.arange(12).reshape(4,3) # let's say this is an n x p matrix
C = B.sum(axis=0) # compute column sums
Cmat = C.reshape(C.shape[0],-1) # reshape to row vector (1 column matrix)
Cq, _ = np.linalg.qr(Cmat, mode='complete') # compute Q -> should be n x n matrix

constrained_B = np.matmul(B, Cq[:,1:Cq.shape[1]]) # should be n x (p-1) matrix (1 column is "lost" due to the constraint)
```

## Orthogonalization of structured part

**When to orthogonalize the structured part?**
- formula = ~ 1 + z + s(x): don't orthog.
- formula = ~ 1 + x + s(x): orthog. s(x) wrt x
- formula = ~ s(x) + s(z): center splines to give one spline the intercept

**When to orthogonalize the unstructured part?**
only orthogonalize the elements that have common features

- formula = ~ 1 + z + s(x) + deep(w1,w2): don't orthog. because there are no common features
- formula = ~ 1 + z + s(x) + deep(x): orthog. deep(x) wrt. s(x)

Have the possibility to define which parts of the formula (different structured and unstructured parts) are orthogonalized to which part, e.g. we have an image and a variable lightening, which can be extracted from the image --> per default no orthogonallization would be done but it might makes sense

→ the user can define a custom orthogonalization function

In order to do this properly we have to find out which expression is actually based on which input variables.

- how to find out which term contains which variables: 
  - take each term
  - the terms have subterms
  - the name of the subterms is code
- parse the code for co_names
  - find overlap of co_names and variable names in the data dict

Example code on how to parse python code and find the co_names

```
import parser

code = 'spline(x1, bs="bs")'
co_names_in_formula = parser.expr(code).compile().co_names
relevant_variables = set(co_names_in_formula).intersection(set(data.columns))

print(relevant_variables)
```

→ gives "x1"

Example code on how to subtract constant and linear from spline:

```
import numpy as np
# formula = ~ 1 + z + lightning + q + o + deep_mod(image)

n = 4
p = 3
B = np.arange(12).reshape(n,p) # let's say this is the spline matrix (evaluated basis function)
B

L = np.arange(n).reshape(n,1) # and this the linear term
intercept_col = np.ones((n, 1))
linearMatrix = np.c_[intercept_col,L]
linearMatrix

C = np.matmul(np.transpose(B), linearMatrix) # compute column sums

Q, _ = np.linalg.qr(C, mode='complete') # compute Q -> should be n x n matrix

Z = Q[:,2:Q.shape[1]]
constrained_B = np.matmul(B, Z)

constrained_B 
# should be n x (p-2) matrix (1 column is "lost" due to the sum-to-zero constraint, 
# one due to the subtraction of the linear part)

P = np.arange(9).reshape(p,p)

np.matmul(np.matmul(np.transpose(Z), P), Z)
biggerB = np.c_[intercept_col,L,constrained_B]

```


## Computation of Lambda

lambda is used to initialize the SDDR and defines the penalties

→ we would like to use the degrees of freedom instead of lambda because they are more easy to interpret


# Implementation

## Testing

Testing with Python

- https://realpython.com/python-testing/
- https://docs.python-guide.org/writing/tests/

Automatic testing for git commits: https://blog.ordix.de/technologien/build-on-commit-mit-jenkins-und-git

**Integrations tests**

- simple_gam
- gamlss

**Unit Tests**

For now we use Python standard library for unit tests `unittest`

- `parse_formula_content`
- `MyDataSet` → Torch Object test
- network: test init, forward (loss), backward

## How to test before pushing to GitHub repo

Every time before a new push from your local repo to the remote an integration and unit tests need to be run successfully:

```
python test.py
python integration_test.py

```

If no error occurs everything is good so go ahead and push your work.

## Formula Parsing

Pipeline for parsing input formulas

**Steps:**

- compute
    - B matrix (done)
    - penalty matrix (done)
        - use stats model to get penalty matrix for each smoothing spline --> maybe define a patsy (userdefined function), which uses `statsmodel`
        - how to get the penalty matrix from `dmatrix`?
        - assemble the different P matrices from different splines and linear part (0 matrix) into a *big* P matrix
    - unstructured features (done)
    - assemble parsed formula contents --> get the information we need from the steps before
- change output to:
    - dictionary called `parsed_formula_content` which is used as a parameter to initialize the SDDR object (in SDDR class definition there is documentation about the output)
    - *big* `meta_datadict` which contains B and unstructured data

**Open Questions:**

- Are the columns that patsy returns for spline smoothing the actual basis functions? → does the output in the design matrix correspond to the k basis functions bi(x)?
    - yes, the output are the k basis functions
    - we did not get the same final results (for Davids example) because we used the penalty matrix, which David provided but is calculated on a different spline function
- How to extract the penalty matrix for the spline smoothings?
    - we think it is not possible to get it from patsy --> the b slines provided by patsy don't return penalties

### Implementation decisions

→ parse structured terms with patsy package: [https://patsy.readthedocs.io/en/latest/overview.html](https://patsy.readthedocs.io/en/latest/overview.html)

*advantage:*

- it automatically creates the correct design matrix, e.g. it considers interactions and factor variables and creates the correct columns for them
- it can handle right-hand formulas → no need for extra check because it will throw an error if that’s not the case
- one can return normal pandas data frames instead of designMatrix objects
- one can define custom functions that can be interpreted and evaluated within the formula, e.g `s(x, param)` where you define your own function s → `def s(x,param)`:
- it can interpret splines:
    - `bs()`: general b-splines [https://patsy.readthedocs.io/en/latest/API-reference.html#patsy.bs](https://patsy.readthedocs.io/en/latest/API-reference.html#patsy.bs)
    - `cr()`: natural cubic splines [https://patsy.readthedocs.io/en/latest/API-reference.html#patsy.cr](https://patsy.readthedocs.io/en/latest/API-reference.html#patsy.cr)
    - `cc()`: cyclic cubic splines [https://patsy.readthedocs.io/en/latest/API-reference.html#patsy.cc](https://patsy.readthedocs.io/en/latest/API-reference.html#patsy.cc)
    - `te()`: tensor product smooth [https://patsy.readthedocs.io/en/latest/API-reference.html#patsy.te](https://patsy.readthedocs.io/en/latest/API-reference.html#patsy.te)

→ parse unstructured terms manually.

### Formula Design and Parsing for SDDR

- one formula for each parameter of the distribution → specified by family
- if parameter should be treated as constant, set to: `~ 1`

### Design of formula

- right hand sided formulas, e.g. `~ x1 + x2`

*non-linear structured effects:*

- specified by `s()`
- use format of `mgcv` R package (Mixed GAM Computation Vehicle with Automatic SmoothnessEstimation) → `s()`: Function used in definition of smooth terms within gammodel formulae. The function does not evaluate a (spline) smooth - it exists purely to help set up a model using spline based smooths
- attributes:
    - `…` : a list of variables that are the covariates that this smooth is a function of
    - `k` : the dimension of the basis used to represent the smooth term. The default depends on the number of variables that the smooth is a function of. k should not be less than the dimension of the null space of the penalty for the term, but will be reset if it is.
    - `bs` : a two letter character string indicating the (penalized) smoothing basis to use
    - others → see: [https://cran.r-project.org/web/packages/mgcv/mgcv.pdf](https://cran.r-project.org/web/packages/mgcv/mgcv.pdf) under “s”
- available penalized smooth basis:
    - `bs="tp"`: Thin plate regression splines
    → `bs="ts"` is as "tp" but with a modification to the smoothing penalty
    - `bs="ds"`: Duchon splines
    - `bs="cr"`: Cubic regression splines
    → `bs="cs"` specifies a shrinkage version of "cr"
    → `bs="cc"` specifies a cyclic cubic regression splines
    - `bs="sos"`: Splines on the sphere
    - `bs="ps"`: P-splines
    → `bs="cp"` gives a cyclic version of a P-spline
    - `bs="re"`: Random effects
    - `bs="mrf"`: Markov Random Fields
    - `bs="gp"`: Gaussian process smooths
    - `bs="so"`: Soap film smooths
- for more information on splines see: [https://cran.r-project.org/web/packages/mgcv/mgcv.pdf](https://cran.r-project.org/web/packages/mgcv/mgcv.pdf) under “smooth.terms”

*deep learning predictors:*

- specified by `d()`
- `d()` can be replaced by a name that is specified in `list_of_deep_models` (a named list of functions specifying a keras model), e.g. `~ 1 + s(x) + my_deep_mod(a,b,c)` → `my_deep_mod` is the name of the neural net specified in `list_of_deep_models` and a,b,c are features modeled via this network

### Parsing of Formulas

*Checkups:*

- check if given distribution name (param. `family`) comes from list of available distributions
- check if all given features (stored in data matrix) have names
- get and check names of given networks → in python: hand them over as dictionary with `{name:network}`?
- check how many parameters the given distribution has (e.g. normal distr. has two parameters) and then check if number of given formulas is too much → drop the formulas that are too much
- check if formulas are one-sided → no `y` before `~` defined

*Formula Parsing:*

1. check formula → get position of `s()`, `te()`, `ti()` and `d()` terms and linear model
2. check if we have an intercept only or NULL model
3. format the formula terms
    - resolve formula formatting problems, e.g. only open but not closing bracket `(s(x)`
    - when `~ .` is defined then retrieve names of all covariates to build the matrix
4. get linear terms
    - retrieve linear part (filter out terms with special characters `s()`, `te()`, `ti()` and `d()`)
    - output data.frame or matrix including all features used in the linear term, e.g. `~ a + b + c` → get matrix with columns a,b,c
    - add a column with 1s if intercept is desired, e.g `~ 1+ a + b + c` → matrix with column of 1s, a,b,c
    - if no linear terms available return NULL
5. get smoothing terms (we don’t consider `te()`, `ti()` smoothers yet)
    - extract smooth terms by special character `s()`
    - extract names from features that are used in the smooth terms
    - construct each smooth term with `smoothCon {mgcv}` → returns the basis functions (as many as defined by `k` (dimension of the basis)) in a matrix format and additional information (e.g. penalty matrix)
    - add a default smoothing penalty ?? (not sure what it does)
    - if no smoothing terms available return NULL
6. get deep terms
    - extract deep terms by network names given by the user
    - for each network return data.frame or matrix with features used by the network
    - if no unstructured terms available return NULL

# User Interface

Interface that connects the user input with the SDDR implementation:

![UI_PySDDR](https://user-images.githubusercontent.com/44869855/154695174-3f61db21-c95c-4efd-b2fb-004ba7a77cfa.png)

