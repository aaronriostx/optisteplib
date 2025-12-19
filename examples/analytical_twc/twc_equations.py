import numpy as np

def radial_displacement(PARAMS, num_nodes=20):

    # Define model parameters
    E = PARAMS[0]
    nu = PARAMS[1]
    ri = PARAMS[2]
    ro = PARAMS[3]
    pi = PARAMS[4]
    po = PARAMS[5]

    # Define the 1d mesh
    r_points = np.linspace(ri, ro, num=num_nodes, endpoint=True)

    # Compute radial displacement
    A = ((ri**2)*(ro**2)*(po-pi))/((ro**2)-(ri**2))
    B = (((ri**2)*pi) - ((ro**2)*po) )/((ro**2)-(ri**2))
    u_r = ((r_points*(1+nu))/E)*((1-(2*nu))*B - (A/(r_points**2)))

    return u_r

def dudE_analytical(PARAMS, num_nodes=20):

    # Define model parameters
    E = PARAMS[0]
    nu = PARAMS[1]
    ri = PARAMS[2]
    ro = PARAMS[3]
    pi = PARAMS[4]
    po = PARAMS[5]

    # Define the 1d mesh
    r_points = np.linspace(ri, ro, num=num_nodes, endpoint=True)

    A = (ri**2*ro**2*(po-pi))/(ro**2 - ri**2)
    B = (ri**2*pi - ro**2*po)/(ro**2 - ri**2)

    deriv = -((nu+1)/(E**2*r_points))*(B*r_points**2*(-2*nu+1) - A)
    return deriv

def dudv_analytical(PARAMS, num_nodes=20):

    # Define model parameters
    E = PARAMS[0]
    nu = PARAMS[1]
    ri = PARAMS[2]
    ro = PARAMS[3]
    pi = PARAMS[4]
    po = PARAMS[5]

    # Define the 1d mesh
    r_points = np.linspace(ri, ro, num=num_nodes, endpoint=True)

    A = (ri**2*ro**2*(po-pi))/(ro**2 - ri**2)
    B = (ri**2*pi - ro**2*po)/(ro**2 - ri**2)

    deriv = (-B*r_points**2 - 4*B*r_points**2*nu - A)/(E*r_points)
    return deriv

def dudri_analytical(PARAMS, num_nodes=20):

    # Define model parameters
    E = PARAMS[0]
    nu = PARAMS[1]
    ri = PARAMS[2]
    ro = PARAMS[3]
    pi = PARAMS[4]
    po = PARAMS[5]

    # Define the 1d mesh
    r_points = np.linspace(ri, ro, num=num_nodes, endpoint=True)

    D = - ri**2 + ro**2  # denominator

    term1 = 2 * pi * ri * (1 - 2*nu) / D
    term2 = 2 * ri * (1 - 2*nu) * (pi * ri**2 - po * ro**2) / D**2
    term3 = -2 * ri**3 * ro**2 * (-pi + po) / (r_points**2 * D**2)
    term4 = -2 * ri * ro**2 * (-pi + po) / (r_points**2 * D)

    return r_points * (nu + 1) * (term1 + term2 + term3 + term4) / E

def dudro_analytical(PARAMS, num_nodes=20):

    # Define model parameters
    E = PARAMS[0]
    nu = PARAMS[1]
    ri = PARAMS[2]
    ro = PARAMS[3]
    pi = PARAMS[4]
    po = PARAMS[5]

    # Define the 1d mesh
    r_points = np.linspace(ri, ro, num=num_nodes, endpoint=True)

    D = - ri**2 + ro**2  # denominator

    term1 = -2 * po * ro * (1 - 2*nu) / D
    term2 = -2 * ro * (1 - 2*nu) * (pi * ri**2 - po * ro**2) / D**2
    term3 = 2 * ri**2 * ro**3 * (-pi + po) / (r_points**2 * D**2)
    term4 = -2 * ri**2 * ro * (-pi + po) / (r_points**2 * D)

    return r_points * (nu + 1) * (term1 + term2 + term3 + term4) / E

def dudpi_analytical(PARAMS, num_nodes=20):

    # Define model parameters
    E = PARAMS[0]
    nu = PARAMS[1]
    ri = PARAMS[2]
    ro = PARAMS[3]
    pi = PARAMS[4]
    po = PARAMS[5]

    # Define the 1d mesh
    r_points = np.linspace(ri, ro, num=num_nodes, endpoint=True)

    first_term = (r_points*(1+nu))/E
    second_term = (ri**2*ro**2)/(r_points**2*(ro**2 - ri**2))
    third_term = (ri**2*(1-2*nu))/(ro**2 - ri**2)

    deriv = first_term*(second_term + third_term)
    return deriv

def dudpo_analytical(PARAMS, num_nodes=20):

    # Define model parameters
    E = PARAMS[0]
    nu = PARAMS[1]
    ri = PARAMS[2]
    ro = PARAMS[3]
    pi = PARAMS[4]
    po = PARAMS[5]

    # Define the 1d mesh
    r_points = np.linspace(ri, ro, num=num_nodes, endpoint=True)

    first_term = (r_points*(1+nu))/E
    second_term = (ri**2*ro**2)/(r_points**2*(ro**2 - ri**2))
    third_term = (ro**2*(1-2*nu))/(ro**2 - ri**2)

    deriv = first_term*(-second_term - third_term)
    return deriv

# Total derivative w.r.t ri

def DuDri_analytical(PARAMS, num_nodes=20):

    # Define model parameters
    E = PARAMS[0]
    nu = PARAMS[1]
    ri = PARAMS[2]
    ro = PARAMS[3]
    pi = PARAMS[4]
    po = PARAMS[5]

    # Define the 1d mesh
    r_points = np.linspace(ri, ro, num=num_nodes, endpoint=True)

    # Compute partial wrt ri
    dudri = dudri_analytical(PARAMS, num_nodes=num_nodes)

    # Compute partial wrt r
    A = ((ri**2)*(ro**2)*(po-pi))/((ro**2)-(ri**2))
    B = (((ri**2)*pi) - ((ro**2)*po) )/((ro**2)-(ri**2))

    first_term = ((1+nu)/E)*(1 - (2*nu))*B
    second_term = ((1+nu)/E)*A*(r_points**(-2))
    dudr = first_term + second_term

    # Assume that DrDri is 1
    DrDri = 1 - np.arange(0, (num_nodes), 1)/(num_nodes-1)

    deriv = dudri + (dudr*DrDri) 

    return deriv

def DuDro_analytical(PARAMS, num_nodes=20):

    # Define model parameters
    E = PARAMS[0]
    nu = PARAMS[1]
    ri = PARAMS[2]
    ro = PARAMS[3]
    pi = PARAMS[4]
    po = PARAMS[5]

    # Define the 1d mesh
    r_points = np.linspace(ri, ro, num=num_nodes, endpoint=True)

    # Compute partial wrt ro
    dudro = dudro_analytical(PARAMS, num_nodes=num_nodes)

    # Compute partial wrt r
    A = ((ri**2)*(ro**2)*(po-pi))/((ro**2)-(ri**2))
    B = (((ri**2)*pi) - ((ro**2)*po) )/((ro**2)-(ri**2))

    first_term = ((1+nu)/E)*(1 - (2*nu))*B
    second_term = ((1+nu)/E)*A*(r_points**(-2))
    dudr = first_term + second_term

    # Assume that DrDro is 1
    DrDro = np.arange(0, (num_nodes), 1)/(num_nodes-1)

    deriv = dudro + (dudr*DrDro) 

    return deriv

def radial_stress(PARAMS, num_nodes=20):

    # Define model parameters
    E = PARAMS[0]
    nu = PARAMS[1]
    ri = PARAMS[2]
    ro = PARAMS[3]
    pi = PARAMS[4]
    po = PARAMS[5]

    # Define the 1d mesh
    r_points = np.linspace(ri, ro, num=num_nodes, endpoint=True)

    # Compute constants
    A = ((ri**2)*(ro**2)*(po-pi))/((ro**2)-(ri**2))
    B = (((ri**2)*pi) - ((ro**2)*po) )/((ro**2)-(ri**2))

    # Compute stress
    sigma_r = A/(r_points**2) + B
    
    return sigma_r

def hoop_stress(PARAMS, num_nodes=20):

    # Define model parameters
    E = PARAMS[0]
    nu = PARAMS[1]
    ri = PARAMS[2]
    ro = PARAMS[3]
    pi = PARAMS[4]
    po = PARAMS[5]

    # Define the 1d mesh
    r_points = np.linspace(ri, ro, num=num_nodes, endpoint=True)

    # Compute constants
    A = ((ri**2)*(ro**2)*(po-pi))/((ro**2)-(ri**2))
    B = (((ri**2)*pi) - ((ro**2)*po) )/((ro**2)-(ri**2))

    # Compute stress
    sigma_theta = -(A/(r_points**2)) + B
    
    return sigma_theta