#include <string>
#include <vector>

#include "io_utils.h"

#pragma once

struct Config
{
    std::string datafile = "data.csv";
    bool transpose = false; // set true if CSV is nodes x records
    int nsub = 200;         // subsample rows; 0 = all
    int nrep = 5;
    int niter = 30000;
    int niterfin = 5000; // (SMC only, kept for completeness)
    int Npatterns = 50;  // importance-sampling patterns
    int ncores = 16;     // OpenMP threads
    double priornu = 1.0 / 0.3;
    double priormu = 1.0 / 0.3;
    double prior_graph_coef = 0.5; // 0.5*sum(D==0)
    std::string prior_graph_name = "exp_0.5";
    unsigned seed = 12345;
    std::string outdir = ".";
    std::vector<double> probas = {1, 1, 1, 10, 5, 5, 0, 0.1, 0.1, 0.1};

    Config() = default;

    Config(int argc, char **argv)
    {
        auto need = [&](int &i) -> std::string
        {
            if (i + 1 >= argc)
                throw std::runtime_error(std::string("missing value for ") + argv[i]);
            return argv[++i];
        };
        for (int i = 1; i < argc; ++i)
        {
            std::string a = argv[i];
            if (a == "--help")
            {
                print_help(argv[0]);
                std::exit(0);
            }
            else if (a == "--datafile")
                this->datafile = need(i);
            else if (a == "--transpose")
                this->transpose = true;
            else if (a == "--nsub")
                this->nsub = std::stoi(need(i));
            else if (a == "--nrep")
                this->nrep = std::stoi(need(i));
            else if (a == "--niter")
                this->niter = std::stoi(need(i));
            else if (a == "--niterfin")
                this->niterfin = std::stoi(need(i));
            else if (a == "--npatterns")
                this->Npatterns = std::stoi(need(i));
            else if (a == "--ncores")
                this->ncores = std::stoi(need(i));
            else if (a == "--priornu")
                this->priornu = std::stod(need(i));
            else if (a == "--priormu")
                this->priormu = std::stod(need(i));
            else if (a == "--priorgraph")
                this->prior_graph_coef = std::stod(need(i));
            else if (a == "--priorname")
                this->prior_graph_name = need(i);
            else if (a == "--probas")
                this->probas = parse_doubles(need(i));
            else if (a == "--seed")
                this->seed = (unsigned)std::stoul(need(i));
            else if (a == "--outdir")
                this->outdir = need(i);
            else
                throw std::runtime_error("unknown option: " + a);
        }
        if (this->probas.size() != 10)
            throw std::runtime_error("--probas must have exactly 10 comma-separated values");
    }
};