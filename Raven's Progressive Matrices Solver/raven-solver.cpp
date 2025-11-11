#include <solver.h>

raven_agent::raven_agent() {}
double raven_agent::ipr(const std::string& image_1, const std::string& image_2) {
    auto calculate_ipr = [](const std::string& image_path) -> double {
        cv::Mat image = cv::imread(image_path, cv::IMREAD_GRAYSCALE);
        if (image.empty()) return 0.0;
        double avg_intensity_all_pixels = cv::mean(image)[0];

        // non_white_mask = image < 240 
        cv::Mat non_white_mask = (image < 240);
        int non_white_count = cv::countNonZero(non_white_mask);

        double avg_intensity_non_white = 0.0;
        if (non_white_count > 0) {
            avg_intensity_non_white = cv::mean(image, non_white_mask)[0];
        }

        // ipr = avg intensity of non-white pixels / avg intensity of total pixels
        double ipr_value = (avg_intensity_all_pixels > 0.0)
            ? (avg_intensity_non_white / avg_intensity_all_pixels)
            : 0.0;

        return ipr_value;
    };

    double ipr_1 = calculate_ipr(image_1);
    double ipr_2 = calculate_ipr(image_2);
    return std::abs(ipr_1 - ipr_2);
}

double raven_agent::dpr(const std::string& image1, const std::string& image2) {
    auto calculate_dpr = [](const std::string& image_path) -> double {
        cv::Mat image = cv::imread(image_path, cv::IMREAD_GRAYSCALE);
        if (image.empty()) return 0.0;

        // non_white_pixels = sum(image < 240)
        cv::Mat non_white_mask = (image < 240);
        int non_white_pixels = cv::countNonZero(non_white_mask);
        double total_pixels = static_cast<double>(image.total());

        double dpr_value = (total_pixels > 0.0)
            ? (non_white_pixels / total_pixels)
            : 0.0;

        return dpr_value;
    };

    double dpr1 = calculate_dpr(image1);
    double dpr2 = calculate_dpr(image2);

    double dpr_difference = std::abs(dpr1 - dpr2);
    return dpr_difference;
}

int raven_agent::raven_solve(const raven_problem& problem) {
    // horizontal
    double dpr_avg1 = ( this->dpr(problem.figures.at("A").visual_filename, problem.figures.at("B").visual_filename)
                        + this->dpr(problem.figures.at("D").visual_filename, problem.figures.at("E").visual_filename))/2.0;
    double dpr_avg2 = ( this->dpr(problem.figures.at("B").visual_filename, problem.figures.at("C").visual_filename)
                        + this->dpr(problem.figures.at("E").visual_filename, problem.figures.at("F").visual_filename))/2.0;
    double ipr_avg1 = ( this->ipr(problem.figures.at("A").visual_filename, problem.figures.at("B").visual_filename)
                        + this->ipr(problem.figures.at("D").visual_filename, problem.figures.at("E").visual_filename))/2.0;
    double ipr_avg2 = ( this->ipr(problem.figures.at("B").visual_filename, problem.figures.at("C").visual_filename)
                        + this->ipr(problem.figures.at("E").visual_filename, problem.figures.at("F").visual_filename))/2.0;

    double dpr_hratio = (dpr_avg1 != 0.0) ? (dpr_avg2 / dpr_avg1) : 0.0;
    double c_h_dpr = this->dpr(problem.figures.at("G").visual_filename, problem.figures.at("H").visual_filename);
    double e_h_dpr = c_h_dpr * dpr_hratio;

    double ipr_hratio = (ipr_avg1 != 0.0) ? (ipr_avg2 / ipr_avg1) : 0.0;
    double c_h_ipr = this->ipr(problem.figures.at("G").visual_filename, problem.figures.at("H").visual_filename);
    double e_h_ipr = c_h_ipr * ipr_hratio;

    // vertical
    double dpr_avg1_v = ( this->dpr(problem.figures.at("A").visual_filename, problem.figures.at("D").visual_filename)
                        + this->dpr(problem.figures.at("B").visual_filename, problem.figures.at("E").visual_filename))/2.0;
    double dpr_avg2_v = ( this->dpr(problem.figures.at("D").visual_filename, problem.figures.at("G").visual_filename)
                        + this->dpr(problem.figures.at("E").visual_filename, problem.figures.at("H").visual_filename))/2.0;
    double ipr_avg1_v = ( this->ipr(problem.figures.at("A").visual_filename, problem.figures.at("D").visual_filename)
                        + this->ipr(problem.figures.at("B").visual_filename, problem.figures.at("E").visual_filename))/2.0;
    double ipr_avg2_v = ( this->ipr(problem.figures.at("D").visual_filename, problem.figures.at("G").visual_filename)
                        + this->ipr(problem.figures.at("E").visual_filename, problem.figures.at("H").visual_filename))/2.0;

    double dpr_vratio = (dpr_avg1_v != 0.0) ? (dpr_avg2_v / dpr_avg1_v) : 0.0;
    double c_h_dpr_v = this->dpr(problem.figures.at("C").visual_filename, problem.figures.at("F").visual_filename);
    double e_v_dpr = c_h_dpr_v * dpr_vratio;

    double ipr_vratio = (ipr_avg1_v != 0.0) ? (ipr_avg2_v / ipr_avg1_v) : 0.0;
    double c_h_ipr_v = this->ipr(problem.figures.at("C").visual_filename, problem.figures.at("F").visual_filename);
    double e_v_ipr = c_h_ipr_v * ipr_vratio;

    int ans = -1;
    double max_similarity_score = -std::numeric_limits<double>::infinity();

    // use probability to calculate chance of using (0.35/0.15) dpr/ipr relations, and also the 50/50 probability that a question has an horziontal or an vertical relationship
    for (int i = 1; i <= 8; ++i) {
        std::string idx = std::to_string(i);

        // horizontal
        double dpr_hi = this->dpr(problem.figures.at("H").visual_filename, problem.figures.at(idx).visual_filename);
        double dpr_hs = this->score(e_h_dpr, dpr_hi);
        double ipr_hi = this->ipr(problem.figures.at("H").visual_filename, problem.figures.at(idx).visual_filename);
        double ipr_hs = this->score(e_h_ipr, ipr_hi);
        double sim_score_h = 0.4 * dpr_hs + 0.1 * ipr_hs;

        // vertical
        double dpr_vi = this->dpr(problem.figures.at("F").visual_filename, problem.figures.at(idx).visualFilename);
        double dpr_vs = this->score(e_v_dpr, dpr_vi);
        double ipr_vi = this->ipr(problem.figures.at("F").visualFilename, problem.figures.at(idx).visualFilename);
        double ipr_vs = this->score(e_v_ipr, ipr_vi);
        double sim_score_v = 0.4 * dpr_vs + 0.1 * ipr_vs;

        double sim_score = sim_score_v + sim_score_h;
        if (sim_score >= max_similarity_score) {
            max_similarity_score = sim_score;
            ans = i;
        }
    }

    return (ans != -1) ? ans : -1;
}

double raven_agent::score(double dpr_1, double dpr_2) {
    return 1.0 - std::abs(dpr_1 - dpr_2);
}

