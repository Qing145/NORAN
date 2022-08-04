import numpy as np
import random
import torch
import math
import params
from random import shuffle


class Reader:
    def __init__(self, path):
        self.ent2id = dict()
        self.rel2id = dict()
        self.id2ent = dict()
        self.id2rel = dict()
        self.h2t = {}
        self.t2h = {}

        self.train_triples = []
        self.valid_triples = []
        self.test_triples = []
        self.start_batch = 0
        self.path = path

        self.A = {}
        self.read_triples()

        self.num_entity = self.num_ent()
        self.num_relation = self.num_rel()
        print('entity&relation: ', self.num_entity, self.num_relation)

        # self.bp_triples_label = self.inject_anomaly()

        # self.num_triples_with_anomalies = len(self.bp_triples_label)
        self.train_data_labels = self.get_data()
        self.test_data_labels, self.test_triples_label, self.test_negatives_with_label = self.get_data_test()


    def num_ent(self):
        return len(self.ent2id)

    def num_rel(self):
        return len(self.rel2id)

    def get_add_ent_id(self, ent):
        if ent in self.ent2id:
            ent_id = self.ent2id[ent]
        else:
            ent_id = len(self.ent2id)
            self.ent2id[ent] = ent_id
            self.id2ent[ent_id] = ent

        return ent_id

    def get_add_rel_id(self, rel):
        if rel in self.rel2id:
            rel_id = self.rel2id[rel]
        else:
            rel_id = len(self.rel2id)
            self.rel2id[rel] = rel_id
            self.id2rel[rel_id] = rel
        return rel_id

    def init_embeddings(self, entity_file, relation_file):
        entity_emb, relation_emb = [], []

        with open(entity_file) as f:
            for line in f:
                entity_emb.append([float(val) for val in line.strip().split()])

        with open(relation_file) as f:
            for line in f:
                relation_emb.append([float(val) for val in line.strip().split()])

        return np.array(entity_emb, dtype=np.float32), np.array(relation_emb, dtype=np.float32)

    def read_triples(self):
        print('Read begin!')
        with open(self.path + '/' + "train" + ".txt", "r") as f:
            for line in f.readlines():
                try:
                    head, rel, tail = line.strip().split("\t")
                except:
                    print(line)
                head_id = self.get_add_ent_id(head)
                rel_id = self.get_add_rel_id(rel)
                tail_id = self.get_add_ent_id(tail)

                self.train_triples.append((head_id, rel_id, tail_id))

                self.A[(head_id, tail_id)] = rel_id
                # self.A[head_id][tail_id] = rel_id

                # generate h2t
                if not head_id in self.h2t.keys():
                    self.h2t[head_id] = set()
                temp = self.h2t[head_id]
                temp.add(tail_id)
                self.h2t[head_id] = temp

                # generate t2h
                if not tail_id in self.t2h.keys():
                    self.t2h[tail_id] = set()
                temp = self.t2h[tail_id]
                temp.add(head_id)
                self.t2h[tail_id] = temp
        print('train:entity&relation: ', self.num_ent(), self.num_rel())

        with open(self.path + '/' + "valid" + ".txt", "r") as f:
            for line in f.readlines():
                try:
                    head, rel, tail = line.strip().split("\t")
                except:
                    print(line)

                if head in self.ent2id and tail in self.ent2id:
                    head_id = self.get_add_ent_id(head)
                    rel_id = self.get_add_rel_id(rel)
                    tail_id = self.get_add_ent_id(tail)

                    self.valid_triples.append((head_id, rel_id, tail_id))
        print('valid:entity&relation: ', self.num_ent(), self.num_rel())

        with open(self.path + '/' + "test" + ".txt", "r") as f:
            for line in f.readlines():
                try:
                    head, rel, tail = line.strip().split("\t")
                except:
                    print(line)

                if head in self.ent2id and tail in self.ent2id:
                    head_id = self.get_add_ent_id(head)
                    rel_id = self.get_add_rel_id(rel)
                    tail_id = self.get_add_ent_id(tail)

                    self.test_triples.append((head_id, rel_id, tail_id))
        print('test:entity&relation: ', self.num_ent(), self.num_rel())
        # for file in ["train", "valid", "test"]:
        #     with open(self.path + '/' + file + ".txt", "r") as f:
        #         for line in f.readlines():
        #             try:
        #                 head, rel, tail = line.strip().split("\t")
        #             except:
        #                 print(line)
        #             head_id = self.get_add_ent_id(head)
        #             rel_id = self.get_add_rel_id(rel)
        #             tail_id = self.get_add_ent_id(tail)
        #
        #             self.triples.append((head_id, rel_id, tail_id))
        #
        #             self.A[(head_id, tail_id)] = rel_id
        #             # self.A[head_id][tail_id] = rel_id
        #
        #             # generate h2t
        #             if not head_id in self.h2t.keys():
        #                 self.h2t[head_id] = set()
        #             temp = self.h2t[head_id]
        #             temp.add(tail_id)
        #             self.h2t[head_id] = temp
        #
        #             # generate t2h
        #             if not tail_id in self.t2h.keys():
        #                 self.t2h[tail_id] = set()
        #             temp = self.t2h[tail_id]
        #             temp.add(head_id)
        #             self.t2h[tail_id] = temp

        print("Read end!")
        return True


    def rand_ent_except(self, ent):
        rand_ent = random.randint(1, self.num_ent() - 1)
        while rand_ent == ent:
            rand_ent = random.randint(1, self.num_ent() - 1)
        return rand_ent


    def generate_anomalous_triples(self, pos_triples):
        neg_triples = []
        for head, rel, tail in pos_triples:
            new_relation = random.randint(0, self.num_relation - 1)
            while new_relation == rel:
                new_relation = random.randint(0, self.num_relation - 1)
            anomaly = (head, new_relation, tail)
            neg_triples.append(anomaly)
        return neg_triples

    def generate_negatives(self, pos_triples):
        neg_triples = []
        for head, rel, tail in pos_triples:
            print("generate:", head, rel, tail)
            for i in range(self.num_relation):
                if i != rel:
                    neg_triples.append((head, i, tail))
        return neg_triples

    # def shred_triples(self, triples):
    #     h_dix = [triples[i][0] for i in range(len(triples))]
    #     r_idx = [triples[i][1] for i in range(len(triples))]
    #     t_idx = [triples[i][2] for i in range(len(triples))]
    #     return h_dix, r_idx, t_idx
    #
    # def shred_triples_and_labels(self, triples_and_labels):
    #     heads = [triples_and_labels[i][0][0] for i in range(len(triples_and_labels))]
    #     rels = [triples_and_labels[i][0][1] for i in range(len(triples_and_labels))]
    #     tails = [triples_and_labels[i][0][2] for i in range(len(triples_and_labels))]
    #     labels = [triples_and_labels[i][1] for i in range(len(triples_and_labels))]
    #     return heads, rels, tails, labels

    def get_data(self):
        # bp_triples_label = self.inject_anomaly()
        bp_triples_with_label = [(self.train_triples[i], 1) for i in range(len(self.train_triples))]

        # labels = [bp_triples_label[i][1] for i in range(len(bp_triples_label))]
        # bp_triples = [bp_triples_label[i][0] for i in range(len(bp_triples_label))]
        bn_triples = self.generate_anomalous_triples(self.train_triples)
        bn_triples_with_label = [(bn_triples[i], 0) for i in range(len(bn_triples))]
        all_triples_with_label = bp_triples_with_label + bn_triples_with_label
        shuffle(all_triples_with_label)
        print("train data is ready!")
        return self.toarray(all_triples_with_label)

    def get_data_test(self):

        test_triples_label = [(self.test_triples[i], 1) for i in range(len(self.test_triples))]
        test_negatives = self.generate_negatives(self.test_triples)
        test_negatives_with_label = [(test_negatives[i], 0) for i in range(len(test_negatives))]

        test_data_label = test_triples_label + test_negatives_with_label
        print("Test data is ready!")

        return self.toarray(test_data_label), self.toarray(test_triples_label), self.toarray(test_negatives_with_label)

    def toarray(self, x):
        return list(x)


# dataset = Reader(params.data_dir_FB)
# print(dataset.train_data_labels[0])