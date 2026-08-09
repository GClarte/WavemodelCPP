#include <iostream>
#include <vector>
#include <string>

#pragma once







void print_help(const char *prog)
{
	std::cout << "Usage: " << prog << " [options]\n"
									  "  --datafile PATH          input CSV of 0/1 values    (default data.csv)\n"
									  "  --transpose              treat CSV as nodes x records (transpose it)\n"
									  "  --nsub N                 subsample this many rows    (default 200; 0 = all)\n"
									  "  --nrep N                 number of replicate chains  (default 5)\n"
									  "  --niter N                iterations per chain        (default 30000)\n"
									  "  --niterfin N             final iters (SMC)           (default 5000)\n"
									  "  --npatterns N            importance patterns         (default 50)\n"
									  "  --ncores N               OpenMP threads              (default 16)\n"
									  "  --priornu X              nu prior rate               (default 1/0.3)\n"
									  "  --priormu X              mu prior rate               (default 1/0.3)\n"
									  "  --priorgraph X           coef in X*sum(D==0)         (default 0.5)\n"
									  "  --priorname STR          label for output filename   (default exp_0.5)\n"
									  "  --probas a,b,...,j       10 comma-separated weights  (default 1,1,1,10,5,5,0,0.1,0.1,0.1)\n"
									  "  --seed N                 RNG seed                    (default 12345)\n"
									  "  --outdir PATH            output directory            (default .)\n"
									  "  --help                   show this message\n";
}



std::vector<double> parse_doubles(const std::string &s)
{
	std::vector<double> v;
	std::stringstream ss(s);
	std::string tok;
	while (std::getline(ss, tok, ','))
		if (!tok.empty())
			v.push_back(std::stod(tok));
	return v;
}



