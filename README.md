# AudioDeepfakeDetection
An ongoing capstone project for the Computational Linguistics, Analytics, Search and Informatics (CLASIC) Master's Program at CU Boulder. Work is currently ongoing and due to be complete May 2026. 


A system to detect audio deepfakes from snippets of speech using an Bi-LSTM model with LPC reflection coefficients, which approximate the shape of the vocal tract. This project views the vocal tract as 16 interconnected tubes, using the reflection coefficients to approximate the widths of the tube openings at the connections. This follows Blue et al's (2022) theory of audio deepfakes being unable to accurately model the vocal tract, however this project employs a slightly different system for estimating the cross-sectional area of the connected "tubes" which is faster and cheaper to generate. 





