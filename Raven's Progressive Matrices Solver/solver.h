#ifndef SOLVER_H
#define SOLVER_H

#include <string>
#include <unordered_map>
#include <opencv2/opencv.hpp>
#include <map>
#include <cmath>
#include <limits>

struct figure {
    std::string visual_filename;
};

struct raven_problem {
    std::map<std::string, figure> figures;
};

class raven_agent {
public:
    double dpr(const std::string&, const std::string&);
    int raven_solve(raven_problem&);
};

#endif