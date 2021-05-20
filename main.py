from utils import *
import pandas as pd
import collections

import nltk
def calculate_tf(tokens):
    """
    Counts the term frequency for each token in the tokens.
    Builds a dictionary with the token as a key and the TF as a value.
    """
    tf = {}
    for token in tokens:
        tf_count = tokens.count(token)
        tf[token] = tf_count
    return tf


def build_inverted_index(data):
    """
       For each document in the collection
       1- preprocess the text, title and author then return them as tokens.
       2- calculate TF for each term in this document
       4- After calculating the TF, iterate over the tokens for the doc[i] to build the inverted index
       The token itself is the key in the dictionary.
       For each key (token) in the dictionary there is a posting list which consists of tuples (doc_id, TF)
       5- Order the dictionary in Alphabetical Order and return it.
       """
    dictionary = {}  # Initialize empty dictionary
    for i in range(len(data)):
        doc = data['body'][i] + data['title'][i] + data['author'][i] + data['bibliography'][i]
        tokens = preprocess_text(doc)
        tf = calculate_tf(tokens)
        for token in set(tokens):
            if token in dictionary.keys():
                dictionary[token].append((data['id'][i], tf[token]))
            else:
                dictionary[token] = [(data['id'][i], tf[token])]

    dictionary = collections.OrderedDict(sorted(dictionary.items()))
    return dictionary


def calculate_number_of_occurrences(dictionary):
    """
    Build a list of dictionaries, each has the term,
    the frequency (Number of times this term appeared in the text) and the posting list
    """
    terms_occ = []  # list of dictionaries
    for item in dictionary:
        freq = 0
        for i in range(len(dictionary[item])):
            freq += dictionary[item][i][1]
        terms_occ.append({
            'term': item,
            'frequency': freq,
            '(doc, tf)': dictionary[item]
        })
    return terms_occ


def sort_dict(terms_with_occ, key, is_reversed=False):
    return sorted(terms_with_occ, key=lambda k: k[key], reverse=is_reversed)


def get_num_of_tokens(data):
    count = 0
    for doc in data:
        count += len(tokenize_text(doc))
    return count


def get_num_of_single_tokens(terms_with_occ, key):
    terms_with_occ = sort_dict(terms_with_occ, key=key)
    count = 0
    for item in terms_with_occ:
        if item[key] == 1:
            count += 1
        else:
            break

    return count


def main():
    data = pd.read_json('docs/cranfield_data.json')
    dictionary = build_inverted_index(data)
    terms_with_occurrences = calculate_number_of_occurrences(dictionary)
    most_freq = sort_dict(terms_with_occurrences, key='frequency', is_reversed=True)[:30]
    num_of_tokens = get_num_of_tokens(data['body'] + data['title'] + data['author'] + data['bibliography'])
    num_of_unique = len(dictionary)
    num_of_single_tokens = get_num_of_single_tokens(terms_with_occurrences, key='frequency')
    print_info(num_of_tokens, num_of_unique, num_of_single_tokens, most_freq, show_docs=False)
    print_dictionary(dictionary, 100)


if __name__ == "__main__":
    main()
