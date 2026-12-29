<p align="center">
  <img src="assets/cover.png" alt="Cover: name tags connected to different places on a globe" width="100%" />
</p>

# Name Origin Classification

This project predicts the origin of a person's name from its spelling. A bidirectional LSTM reads the name as a sequence of character n-grams and assigns it to one of 13 classes.

| Model | Accuracy on the test set |
| --- | --- |
| Single characters (N = 1) | 0.72 |
| Bigrams (N = 2) | 0.72 |

## Usage

```bash
git clone https://github.com/nicolezattarin/Name-origin-classification.git
cd Name-origin-classification/src
```

**1. Prepare the n-grams**, here with N = 2:

```bash
python preprocessing.py --ngrams 2
```

**2. Train the model:**

```bash
python train.py --ngram 2 --epochs 10
```

If `data/ngrams_2` already contains a trained model, training continues from it.

**3. Evaluate it:**

```bash
python train.py --ngram 2 --test
```

Run `python train.py -h` for the other options, such as the learning rate, batch size and size of the hidden layer.

## Data

The dataset contains more than 140,000 names with a label for their origin. It was collected from Wikipedia by a team led by Steven Skiena, and is described in *Name-ethnicity classification from open sources* (see [Citation](#citation)).

The labels are those of the original dataset:

| Class | Label |
| --- | --- |
| 0 | Asian, GreaterEastAsian, EastAsian |
| 1 | Asian, GreaterEastAsian, Japanese |
| 2 | Asian, IndianSubContinent |
| 3 | GreaterAfrican, Africans |
| 4 | GreaterAfrican, Muslim |
| 5 | GreaterEuropean, British |
| 6 | GreaterEuropean, EastEuropean |
| 7 | GreaterEuropean, Jewish |
| 8 | GreaterEuropean, WestEuropean, French |
| 9 | GreaterEuropean, WestEuropean, Germanic |
| 10 | GreaterEuropean, WestEuropean, Hispanic |
| 11 | GreaterEuropean, WestEuropean, Italian |
| 12 | GreaterEuropean, WestEuropean, Nordic |

### Preprocessing

1. Join first, middle and last names into one string, for example `"John Smith"`.
2. Split the string into n-grams. With N = 2, `"John Smith"` becomes `["Jo", "oh", "hn", "n ", " S", "Sm", "mi", "it", "th"]`.
3. Count how often each n-gram appears in the dataset, and build a vocabulary from the counts.

## Model

The network is a bidirectional LSTM with one layer. The input is the sequence of n-grams, and the output is a probability for each of the 13 classes. It is trained with Adam and the categorical cross-entropy loss.

<p align="center">
  <img src="imgs/net.png" alt="Bidirectional LSTM applied to the bigrams of a name" width="450" />
</p>

## Results

The models were trained for only a few epochs, mainly to test the approach. More training or more data could improve them.

**Bigrams (N = 2)**

<p align="center">
  <img src="imgs/2gram.png" alt="Test results of the bigram model" width="700" />
</p>

**Single characters (N = 1)**

<p align="center">
  <img src="imgs/char.png" alt="Test results of the character model" width="700" />
</p>

## Citation

If you use the data, please cite:

```bibtex
@inproceedings{ambekar2009name,
  title        = {Name-ethnicity classification from open sources},
  author       = {Ambekar, Anurag and Ward, Charles and Mohammed, Jahangir and Male, Swapna and Skiena, Steven},
  booktitle    = {Proceedings of the 15th ACM SIGKDD International Conference on Knowledge Discovery and Data Mining},
  pages        = {49--58},
  year         = {2009},
  organization = {ACM}
}
```

## License

Released under the [MIT License](LICENSE).
