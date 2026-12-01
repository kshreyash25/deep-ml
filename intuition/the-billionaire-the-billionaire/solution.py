def typical_person(salaries):
    # salaries: one number per person in the room, in thousands
    # return the salary of a typical person
    salaries.sort()
    if(len(salaries)%2==0):
        return (salaries[(len(salaries)//2)-1]+salaries[len(salaries)//2])/2
    else:
        return salaries[(len(salaries)//2)]
    pass
