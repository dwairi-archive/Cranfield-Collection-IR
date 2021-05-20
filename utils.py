import nltk
from nltk.stem.porter import *
from nltk.corpus import stopwords


def tokenize_text(text):
    return nltk.word_tokenize(text)


def stem_word(tokens):
    stemmer = PorterStemmer()
    return [stemmer.stem(word) for word in tokens]


def remove_stop_words(tokens):
    stop_words = set(stopwords.words('english'))
    return [token for token in tokens if token not in stop_words]


def remove_short_words(text):
    return re.sub(r'\b\w{1,2}\b', '', text)


def normalize_text(text):
    return re.sub('[^A-Za-z]+', ' ', text)


def preprocess_text(text):
    normalized_text = normalize_text(text)
    normalized_text = remove_short_words(normalized_text)
    tokens = tokenize_text(normalized_text)
    tokens = remove_stop_words(tokens)
    tokens = stem_word(tokens)
    tokens = remove_stop_words(tokens)
    return tokens


def print_info(tokens, unique_tokens, single_tokens, most_freq, show_docs=True):
    print('Number of tokens: ' + str(tokens))
    print('Number of unique words: ' + str(unique_tokens))
    print('Number of words that occurred only once in the text: ' + str(single_tokens))
    print('Average number of tokens per document: ' + str(tokens / 1400))
    print('--------------------------------------------------------------')
    print('Most 30 frequent words with their respective information:')
    for item in most_freq[:30]:
        print('TERM: ' + item['term'])
        print('FREQUENCY: ' + str(item['frequency']))
        if show_docs:
            print('DOC, TF: ' + str(item['(doc, tf)']) + '\n')
    print('--------------------------------------------------------------\n')


def print_dictionary(dictionary, num_of_terms):
    count = 0
    for item in dictionary:
        print("---------------------------------------------------------------------")
        print("TERM: " + item)
        print("Document Frequency: " + str(len(dictionary[item])))
        print("POSTING_LIST with TF in each document: TUPLE(Document_ID, TF) :")
        print(dictionary[item])
        count += 1
        if count == num_of_terms:
            break
