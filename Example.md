```Python
import time
import numpy as np
from model.gbdnnr import DeepRegressor
from sklearn.model_selection import train_test_split
from dataset.data_util import dataset


random_state = 111
np.random.seed(random_state)


X, y = dataset("atp1d.arff")

x_train, x_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=random_state
)

model = DeepRegressor(
    iter=200,
    eta=1,
    learning_rate=0.01,
    total_nn=600,
    num_nn_step=100,
    batch_size=128,
    early_stopping=5,
    random_state=random_state,
    l2=0.1,
    dropout=0.1,
    record=True,
    freezing=True,
)

t0 = time.process_time()
model.fit(x_train, y_train, x_test, y_test)
print("time", time.process_time() - t0)
print("score", model.score(x_test, y_test))
```